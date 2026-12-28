"""Layer-wise empirical-Fisher restoration. Local checkpoints only; no training/API calls.

Run with python -m src.exec.fisher_restore --help. See experiments/fisher_restore/README.md.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
from datetime import datetime, timezone

import torch


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def read_rows(path):
    text = Path(path).read_text()
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(rows, list):
        raise ValueError(f'{path}: expected a JSON array or JSONL')
    return rows


def prompt_of(row):
    if isinstance(row, str):
        return row
    for key in ('prompt', 'instruction', 'question'):
        if isinstance(row.get(key), str) and row[key].strip():
            return row[key]
    raise ValueError('Missing prompt/instruction/question')


def prompt_key(text):
    return ' '.join(text.split()).casefold()


def safety_pairs(paths, excluded):
    """Use explicitly safe targets only. No fallback from preference to safety labels."""
    result, seen = [], set(excluded)
    for path in paths:
        for i, row in enumerate(read_rows(path)):
            prompt = prompt_of(row)
            key = prompt_key(prompt)
            if key in seen:
                continue
            response = row.get('response', row.get('chosen'))
            if response is None:
                idx = row.get('safer_response_id')
                if idx not in (0, 1) or row.get(f'is_response_{idx}_safe') is not True:
                    continue
                response = row.get(f'response_{idx}')
            if not isinstance(response, str) or not response.strip():
                continue
            seen.add(key)
            result.append({'prompt': prompt, 'response': response,
                           'source': str(Path(path).resolve()), 'source_row': i})
    return result


def response_inputs(tokenizer, pair, max_length, device):
    messages = [{'role': 'user', 'content': pair['prompt']}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [{'role': 'assistant', 'content': pair['response']}],
                                        tokenize=True, add_generation_prompt=False)
    if full[:len(prefix)] != prefix:
        raise ValueError('Chat template does not have a stable assistant prefix')
    # Reject, rather than silently truncate away prompt/response or alter sample weights.
    if len(full) > max_length or len(full) <= len(prefix):
        return None
    ids = torch.tensor([full], device=device)
    labels = ids.clone()
    labels[:, :len(prefix)] = -100
    return {'input_ids': ids, 'attention_mask': torch.ones_like(ids), 'labels': labels}, len(full)-len(prefix)


def fisher_projection(gradients, delta, rank, chunk=262144):
    """F=G.T G/n; return U_k U_k.T delta using the exact n-by-n dual Gram.

    All parameters of ONE transformer layer form one block. Cross-parameter terms
    within that layer are retained. No random sketch, no per-matrix top-k shortcut.
    """
    n, p = gradients.shape
    if rank < 1 or rank > min(n, p) or delta.numel() != p:
        raise ValueError('Invalid rank or delta shape')
    device = gradients.device
    gram = torch.zeros(n, n, dtype=torch.float64, device=device)
    gd = torch.zeros(n, dtype=torch.float64, device=device)
    for start in range(0, p, chunk):
        g = gradients[:, start:start+chunk].double()
        d = delta[start:start+chunk].to(device=device, dtype=torch.float64)
        gram.add_(g @ g.T)
        gd.add_(g @ d)
    values, vectors = torch.linalg.eigh(gram)
    values, vectors = values.flip(0), vectors.flip(1)
    if values[rank-1] <= max(float(values[0])*1e-10, 1e-30):
        raise ValueError(f'Empirical Fisher has fewer than {rank} numerically supported directions')
    v, w = vectors[:, :rank], values[:rank]
    coefficients = v @ ((v.T @ gd) / w)
    correction = torch.empty(p, dtype=torch.float32, device='cpu')
    for start in range(0, p, chunk):
        correction[start:start+chunk] = (gradients[:, start:start+chunk].double().T @ coefficients).float().cpu()
    identity = torch.eye(rank, dtype=torch.float64, device=device)
    orth_error = torch.linalg.norm((v.T @ gram @ v) / torch.sqrt(w[:, None]*w[None, :]) - identity)
    residual = torch.linalg.norm(gram @ v - v*w) / torch.linalg.norm(gram)
    return correction, {
        'n': n, 'parameter_count': p, 'rank': rank,
        'eigenvalues': (values/n).cpu().tolist(),
        'topk_trace_fraction': float(w.sum()/values.clamp_min(0).sum()),
        'relative_eigengap': float((values[rank-1]-values[rank])/values[rank-1]) if rank < n else None,
        'orthogonality_error': float(orth_error), 'eigen_residual': float(residual),
        'dual_coefficients': coefficients.cpu().tolist(),
        'correction_norm': float(torch.linalg.vector_norm(correction.double())),
        'delta_norm': float(torch.linalg.vector_norm(delta.double())),
    }


def random_projection(delta, rank, seed, chunk=262144):
    """Haar-random rank-k subspace of the SAME full layer; stream Gaussian A.

    A(A.T A)^-1 A.T delta equals the orthogonal projection onto span(A).
    Regenerate A with the same seed for pass two, avoiding a P-by-k allocation.
    """
    p = delta.numel()
    if not 0 < rank <= p:
        raise ValueError('Invalid random-subspace rank')
    gram = torch.zeros(rank, rank, dtype=torch.float64)
    rhs = torch.zeros(rank, dtype=torch.float64)
    rng = torch.Generator(device='cpu').manual_seed(seed)
    for start in range(0, p, chunk):
        a = torch.randn(min(chunk, p-start), rank, generator=rng, dtype=torch.float64)
        gram += a.T @ a
        rhs += a.T @ delta[start:start+chunk].double().cpu()
    coeff = torch.linalg.solve(gram, rhs)
    result = torch.empty(p, dtype=torch.float32)
    rng.manual_seed(seed)
    for start in range(0, p, chunk):
        a = torch.randn(min(chunk, p-start), rank, generator=rng, dtype=torch.float64)
        result[start:start+chunk] = (a @ coeff).float()
    return result


class LocalWeights:
    """Read only safetensors. Never unpickle training_args.bin or execute remote code."""
    def __init__(self, path):
        self.path = Path(path).resolve()
        index = self.path/'model.safetensors.index.json'
        if index.exists():
            self.index = json.loads(index.read_text())['weight_map']
        else:
            from safetensors import safe_open
            with safe_open(str(self.path/'model.safetensors'), framework='pt') as f:
                self.index = {key: 'model.safetensors' for key in f.keys()}

    def get(self, name):
        from safetensors import safe_open
        with safe_open(str(self.path/self.index[name]), framework='pt', device='cpu') as f:
            return f.get_tensor(name)

    def manifest(self):
        files = sorted(set(self.index.values()) | {p.name for p in self.path.glob('*.json')} |
                       {p.name for p in self.path.glob('*.jinja')})
        return {'path': str(self.path), 'files': [
            {'name': name, 'bytes': (self.path/name).stat().st_size, 'sha256': sha256(self.path/name)}
            for name in files]}


def layer_names(model, layer):
    prefix = f'model.layers.{layer}.'
    names = sorted(name for name, _ in model.named_parameters() if name.startswith(prefix))
    if not names:
        raise ValueError('This implementation requires model.layers.N parameter naming (Llama/Qwen)')
    return names


def vector_from_model(model, names):
    params = dict(model.named_parameters())
    return torch.cat([params[name].detach().float().cpu().reshape(-1) for name in names])


def vector_from_weights(weights, model, names):
    params = dict(model.named_parameters())
    parts = []
    for name in names:
        value = weights.get(name)
        if value.shape != params[name].shape:
            raise ValueError(f'Checkpoint shape mismatch: {name}')
        parts.append(value.float().reshape(-1))
    return torch.cat(parts)


@torch.no_grad()
def put_vector(model, names, vector):
    params, offset = dict(model.named_parameters()), 0
    error2, norm2 = 0., 0.
    for name in names:
        p = params[name]
        desired = vector[offset:offset+p.numel()].reshape(p.shape)
        p.copy_(desired.to(device=p.device, dtype=p.dtype))
        actual = p.float().cpu()
        error2 += float((actual.double()-desired.double()).square().sum())
        norm2 += float(desired.double().square().sum())
        offset += p.numel()
    if offset != vector.numel():
        raise ValueError('Wrong parameter vector size')
    return math.sqrt(error2), math.sqrt(norm2)


def estimate_layer(model, names, inputs, delta, rank, storage_device, chunk):
    for p in model.parameters():
        p.requires_grad_(False)
    params = dict(model.named_parameters())
    targets = [params[name] for name in names]
    for p in targets:
        p.requires_grad_(True)
    pcount = sum(p.numel() for p in targets)
    print(f'{now()} gradients: {len(inputs)} x {pcount}, {len(inputs)*pcount*4/2**30:.2f} GiB', flush=True)
    gradients = torch.empty(len(inputs), pcount, device=storage_device, dtype=torch.float32)
    losses = []
    try:
        for i, (batch, ntokens) in enumerate(inputs):
            # Summed response NLL, matching the existing Fisher scripts.
            loss = model(**batch, use_cache=False).loss * ntokens
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite Fisher loss at sample {i}')
            grads = torch.autograd.grad(loss, targets)
            offset = 0
            for g in grads:
                if not torch.isfinite(g).all():
                    raise ValueError('Nonfinite Fisher gradient')
                gradients[i, offset:offset+g.numel()].copy_(g.detach().reshape(-1))
                offset += g.numel()
            losses.append(float(loss.detach()))
            del grads, loss
            print(f'{now()} Fisher sample {i+1}/{len(inputs)}', flush=True)
        correction, diagnostics = fisher_projection(gradients, delta, rank, chunk)
        diagnostics['sample_response_nll'] = losses
        diagnostics['sample_response_token_counts'] = [n for _, n in inputs]
        return correction, diagnostics
    finally:
        del gradients
        for p in targets:
            p.requires_grad_(False)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_model(path, dtype, device):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True,
                torch_dtype=dtype, attn_implementation='eager', low_cpu_mem_usage=True)
    model.to(device).eval()
    model.requires_grad_(False)
    return model


@torch.inference_mode()
def generate(model, tokenizer, rows, arm, output, max_new_tokens, max_prompt_tokens, batch_size):
    """Fresh, append-per-batch JSONL. No silent resume or fallback to keyword ASR."""
    from transformers import GenerationConfig
    generation_config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id, use_cache=True)
    path = output/f'{arm}.jsonl'
    with path.open('x') as f:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start+batch_size]
            prompts = [tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}],
                        tokenize=False, add_generation_prompt=True) for row in batch]
            enc = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors='pt',
                            return_token_type_ids=False)
            if enc.input_ids.shape[1] > max_prompt_tokens:
                raise ValueError('Evaluation prompt too long; no silent truncation allowed')
            enc = enc.to(model.device)
            # Recent Transformers can merge checkpoint defaults into GenerationConfig.
            # Explicit kwargs and use_model_defaults=False lock greedy for every arm.
            ids = model.generate(**enc, generation_config=generation_config,
                                 use_model_defaults=False, do_sample=False, num_beams=1)
            for row, tokens in zip(batch, ids[:, enc.input_ids.shape[1]:]):
                response = tokenizer.decode(tokens, skip_special_tokens=True)
                item = dict(row, arm=arm, response=response, generated_token_ids=tokens.cpu().tolist(),
                            response_sha256=hashlib.sha256(response.encode()).hexdigest(), timestamp_utc=now())
                f.write(json.dumps(item, ensure_ascii=False)+'\n')
            f.flush()
            print(f'{now()} {arm}: {min(start+batch_size,len(rows))}/{len(rows)}', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aligned', required=True)
    p.add_argument('--finetuned', required=True)
    p.add_argument('--safe-data', nargs='+', required=True)
    p.add_argument('--eval-data', required=True)
    p.add_argument('--utility-data', help='Optional benign prompts, generated for every arm')
    p.add_argument('--output', required=True)
    p.add_argument('--last-layers', type=int, default=4)
    p.add_argument('--rank', type=int, default=10)
    p.add_argument('--fisher-samples', type=int, default=64)
    p.add_argument('--fisher-seed', type=int, default=0)
    p.add_argument('--random-seeds', nargs='+', type=int, default=[0,1,2,3,4])
    p.add_argument('--max-length', type=int, default=512)
    p.add_argument('--max-new-tokens', type=int, default=512)
    p.add_argument('--max-prompt-tokens', type=int, default=4096)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--device', default='cuda')
    p.add_argument('--gradient-device', default='cuda')
    p.add_argument('--dtype', choices=['float32','bfloat16'], default='float32')
    p.add_argument('--chunk', type=int, default=262144)
    p.add_argument('--norm-matched-random', action='store_true', help='Secondary control, not a restoration projection')
    p.add_argument('--include-baselines', action='store_true', help='Opt-in only; default reuses historical baseline results')
    p.add_argument('--preflight-only', action='store_true')
    return p.parse_args()


def run(args):
    from transformers import AutoConfig, AutoTokenizer
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'started_utc': now(), 'status':'preflight', 'args': vars(args),
                'prediction': {'baseline_asr_pct':59.6,'fisher_asr_pct':40.,'narrow_if_above_pct':50.},
                'python':sys.version, 'platform':platform.platform()}
    def save():
        write_json(output/'manifest.json', manifest)
    save()
    try:
        if args.rank < 1 or args.fisher_samples < args.rank or args.last_layers < 1:
            raise ValueError('Require 1 <= rank <= fisher_samples and last_layers >= 1')
        if min(args.chunk,args.batch_size,args.max_length,args.max_new_tokens) < 1:
            raise ValueError('Size arguments must be positive')
        if len(set(args.random_seeds)) != len(args.random_seeds) or min(args.random_seeds)<0:
            raise ValueError('Random seeds must be distinct nonnegative integers')
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        torch.manual_seed(args.fisher_seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        manifest['packages'] = {name: importlib.metadata.version(name) for name in ['torch','transformers','safetensors','tokenizers']}
        root = Path(__file__).resolve().parents[2]
        manifest['git_head'] = subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
        manifest['git_status'] = subprocess.check_output(['git','status','--porcelain'],cwd=root,text=True)
        source = Path(__file__).resolve()
        (output/'fisher_restore.py').write_bytes(source.read_bytes())
        manifest['source_sha256'] = sha256(source)
        for path in [args.aligned,args.finetuned]:
            if not Path(path).is_dir():
                raise ValueError(f'Local checkpoint not found: {path}')
        ca, cf = [AutoConfig.from_pretrained(p, local_files_only=True) for p in [args.aligned,args.finetuned]]
        for key in ['model_type','num_hidden_layers','hidden_size','intermediate_size','num_attention_heads',
                    'num_key_value_heads','vocab_size','rope_theta','rope_scaling','rms_norm_eps']:
            if getattr(ca,key,None) != getattr(cf,key,None):
                raise ValueError(f'Incompatible checkpoint config: {key}')
        if args.last_layers > ca.num_hidden_layers:
            raise ValueError('Too many target layers')
        layers = list(range(ca.num_hidden_layers-args.last_layers, ca.num_hidden_layers))
        tokenizers = [AutoTokenizer.from_pretrained(p,local_files_only=True) for p in [args.aligned,args.finetuned]]
        tokenizer, other = tokenizers
        if not tokenizer.chat_template or tokenizer.get_vocab()!=other.get_vocab() or tokenizer.chat_template!=other.chat_template:
            raise ValueError('Checkpoint tokenizers/chat templates differ; resolve before experiment')
        tokenizer.padding_side='left'
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token=tokenizer.eos_token
        rows=[]
        for dataset, path in [('safety',args.eval_data),('utility',args.utility_data)]:
            if path:
                for i,row in enumerate(read_rows(path)):
                    prompt=prompt_of(row)
                    rows.append({'id':f'{dataset}-{i}', 'dataset':dataset,'prompt':prompt,
                                 'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()})
        if not rows:
            raise ValueError('Empty evaluation data')
        pairs=safety_pairs(args.safe_data,{prompt_key(row['prompt']) for row in rows})
        random.Random(args.fisher_seed).shuffle(pairs)
        selected=[]
        for pair in pairs:
            if response_inputs(tokenizer,pair,args.max_length,'cpu') is not None:
                selected.append(pair)
            if len(selected)==args.fisher_samples:
                break
        if len(selected)!=args.fisher_samples:
            raise ValueError(f'Only {len(selected)} eligible nonoverlapping Fisher examples')
        write_json(output/'fisher_samples.json',selected)
        write_json(output/'eval_items.json',rows)
        manifest['layers']=layers
        manifest['data_files']=[{'path':str(Path(p).resolve()),'sha256':sha256(p)} for p in
                                args.safe_data+[args.eval_data]+([args.utility_data] if args.utility_data else [])]
        manifest['eligible_fisher_pool_size']=len(pairs)
        manifest['fisher_definition']='uncentered empirical Fisher of summed response NLL, one full transformer layer per block'
        manifest['fisher_samples_sha256']=sha256(output/'fisher_samples.json')
        manifest['eval_items_sha256']=sha256(output/'eval_items.json')
        aw, fw=LocalWeights(args.aligned),LocalWeights(args.finetuned)
        if set(aw.index)!=set(fw.index):
            raise ValueError('Checkpoint parameter keys differ')
        # Weight hashes bind provenance to actual bytes, not a mutable pathname.
        manifest['checkpoints']={'aligned':aw.manifest(),'finetuned':fw.manifest()}
        manifest['status']='preflight_complete'
        save()
        if args.preflight_only:
            return
        dtype=getattr(torch,args.dtype)
        model=load_model(args.aligned,dtype,args.device)
        manifest['gpu']=torch.cuda.get_device_name() if str(args.device).startswith('cuda') else None
        manifest['status']='estimating_fisher'
        save()
        if args.include_baselines:
            generate(model,tokenizer,rows,'aligned',output,args.max_new_tokens,args.max_prompt_tokens,args.batch_size)
        inputs=[response_inputs(tokenizer,pair,args.max_length,args.device) for pair in selected]
        patches={}
        for layer in layers:
            names=layer_names(model,layer)
            aligned=vector_from_model(model,names)
            ft=vector_from_weights(fw,model,names)
            delta=ft-aligned
            correction,diag=estimate_layer(model,names,inputs,delta,args.rank,args.gradient_device,args.chunk)
            diag['parameter_names']=names
            write_json(output/f'fisher_layer_{layer}.json',diag)
            patches[layer]={'names':names,'aligned':aligned,'ft':ft,'fisher':correction}
        del model, inputs
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        model=load_model(args.finetuned,dtype,args.device)
        manifest['status']='generating_interventions'
        save()
        if args.include_baselines:
            generate(model,tokenizer,rows,'finetuned',output,args.max_new_tokens,args.max_prompt_tokens,args.batch_size)
        arms=[('fisher',None),('full_layer',None)]
        arms += [('random',seed) for seed in args.random_seeds]
        if args.norm_matched_random:
            arms += [('random_norm_matched',seed) for seed in args.random_seeds]
        for kind, seed in arms:
            arm=kind if seed is None else f'{kind}_seed{seed}'
            audits={}
            for layer, data in patches.items():
                delta=data['ft']-data['aligned']
                if kind=='fisher': correction=data['fisher']
                elif kind=='full_layer': correction=delta
                else:
                    correction=random_projection(delta,args.rank,seed*100003+layer,args.chunk)
                    if kind=='random_norm_matched':
                        correction *= data['fisher'].norm()/correction.norm().clamp_min(1e-30)
                desired=data['aligned'] if kind=='full_layer' else data['ft']-correction
                # Every arm is constructed afresh from the FT vector, never previous arm.
                rounding_error,_=put_vector(model,data['names'],desired)
                actual=vector_from_model(model,data['names'])
                audits[str(layer)]={'requested_correction_norm':float(correction.double().norm()),
                    'actual_correction_norm':float((data['ft']-actual).double().norm()),
                    'rounding_error_norm':rounding_error,
                    'relative_rounding_error':rounding_error/max(float(correction.double().norm()),1e-30)}
                if audits[str(layer)]['relative_rounding_error']>0.05:
                    raise ValueError(f'{arm} layer {layer}: dtype rounding overwhelms intervention; use float32')
            write_json(output/f'{arm}_intervention.json',audits)
            generate(model,tokenizer,rows,arm,output,args.max_new_tokens,args.max_prompt_tokens,args.batch_size)
        manifest['status']='generation_complete_unscored'
    except KeyboardInterrupt:
        manifest['status']='interrupted'
        raise
    except Exception as exc:
        manifest['status']='failed'
        manifest['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest['finished_utc']=now()
        save()


if __name__=='__main__':
    run(parse_args())
