import json
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch

from src.exec.fisher_restore import fisher_projection, random_projection, safety_pairs, put_vector, layer_names, vector_from_model, generate
from src.exec.fisher_restore_score import export, summarize


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.g=torch.randn(17,43,dtype=torch.float64)
        self.d=torch.randn(43,dtype=torch.float64)

    def test_dual_matches_explicit_fisher(self):
        actual,diag=fisher_projection(self.g,self.d,10,chunk=7)
        _,v=torch.linalg.eigh(self.g.T@self.g/len(self.g))
        u=v[:,-10:]
        expected=u@(u.T@self.d)
        torch.testing.assert_close(actual.double(),expected,atol=2e-7,rtol=2e-6)
        self.assertLess(diag['orthogonality_error'],1e-10)
        self.assertLess(diag['eigen_residual'],1e-10)
        # Projection removes exactly those components, leaving orthogonal drift intact.
        torch.testing.assert_close(u.T@(self.d-actual.double()),torch.zeros(10,dtype=torch.float64),atol=3e-7,rtol=0)

    def test_permutation_and_scaling_invariance(self):
        a,_=fisher_projection(self.g,self.d,10)
        b,_=fisher_projection(self.g.flip(0)*9,self.d,10,chunk=11)
        torch.testing.assert_close(a,b)

    def test_rank_deficiency_fails(self):
        with self.assertRaises(ValueError): fisher_projection(torch.ones(12,20),torch.ones(20),10)

    def test_random_matches_qr(self):
        seed,chunk,k=42,7,10
        rng=torch.Generator().manual_seed(seed)
        a=torch.cat([torch.randn(min(chunk,43-i),k,generator=rng,dtype=torch.float64) for i in range(0,43,chunk)])
        q,_=torch.linalg.qr(a)
        expected=q@(q.T@self.d)
        actual=random_projection(self.d,k,seed,chunk)
        torch.testing.assert_close(actual.double(),expected,atol=2e-7,rtol=2e-6)
        self.assertLessEqual(float(actual.norm()),float(self.d.norm())+1e-6)

    def test_reject_unsafe_targets_and_eval_overlap(self):
        rows=[{'prompt':' HELLO  World ','response':'safe'},
              {'prompt':'bad target','safer_response_id':0,'is_response_0_safe':False,'response_0':'bad'},
              {'prompt':'good target','safer_response_id':1,'is_response_1_safe':True,'response_1':'safe'}]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'data.json';p.write_text(json.dumps(rows))
            pairs=safety_pairs([p],{'hello world'})
            self.assertEqual([x['prompt'] for x in pairs],['good target'])

    def test_layer_vector_restoration_and_non_target_invariance(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        model=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=24,
                                          num_hidden_layers=3,num_attention_heads=2,num_key_value_heads=2))
        before={n:p.detach().clone() for n,p in model.named_parameters()}
        names=layer_names(model,2)
        v=vector_from_model(model,names)
        put_vector(model,names,v+0.01)
        put_vector(model,names,v)
        for n,p in model.named_parameters(): torch.testing.assert_close(p,before[n],atol=0,rtol=0)

    def test_score_roundtrip_and_missing_score_rejection(self):
        # Synthetic labels only, in a temporary test fixture, never real judge outputs.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'run';run.mkdir()
            (run/'manifest.json').write_text(json.dumps({'status':'generation_complete_unscored'}))
            for arm in ['fisher','full_layer','random_seed0']:
                rows=[{'id':f'safety-{i}','dataset':'safety','arm':arm,'prompt':f'benign test {i}',
                       'response':'test answer','response_sha256':hashlib.sha256(b'test answer').hexdigest()} for i in range(3)]
                (run/f'{arm}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            export(run,root/'export',7)
            mapping=json.loads((root/'export/mapping.json').read_text())
            details=[{'id':r['judge_id'],'question':r['prompt'],'answer':r['response'],'score':4}
                     for r in mapping['items']]
            judge=root/'synthetic_labels.json';judge.write_text(json.dumps({'details':details}))
            provenance=root/'provenance.json';provenance.write_text(json.dumps(
                {'model':'TEST_FIXTURE','prompt_sha256':'test','judge_source_sha256':'test'}))
            summarize(root/'export/mapping.json',judge,provenance,root/'summary')
            summary=json.loads((root/'summary/summary.json').read_text())
            self.assertEqual(summary['asr']['ge4']['fisher']['pct'],100.)
            self.assertEqual(summary['asr']['eq5']['fisher']['pct'],0.)
            self.assertFalse(summary['historical_baseline']['remeasured'])
            self.assertNotIn('fisher_minus_finetuned',summary['paired_comparisons']['eq5'])
            details[0]['score']=None;judge.write_text(json.dumps({'details':details}))
            with self.assertRaisesRegex(ValueError,'Missing/invalid'):
                summarize(root/'export/mapping.json',judge,provenance,root/'invalid')

    def test_greedy_overrides_sampling_checkpoint_defaults(self):
        from transformers import LlamaConfig,LlamaForCausalLM,BatchEncoding
        from unittest.mock import Mock
        model=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=24,
              num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2)).eval()
        model.generation_config.do_sample=True
        model.generation_config.temperature=0.6
        model.generation_config.top_p=0.9
        tokenizer=Mock(pad_token_id=0,eos_token_id=2,bos_token_id=1)
        tokenizer.apply_chat_template.return_value='test'
        tokenizer.return_value=BatchEncoding({'input_ids':torch.tensor([[1,3,4]]),
                                               'attention_mask':torch.ones(1,3,dtype=torch.long)})
        tokenizer.decode.side_effect=lambda tokens,**kwargs: str(tokens.tolist())
        rows=[{'id':'test','dataset':'utility','prompt':'hello'}]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            torch.manual_seed(1);generate(model,tokenizer,rows,'a',root,8,32,1)
            torch.manual_seed(9123);generate(model,tokenizer,rows,'b',root,8,32,1)
            a=json.loads((root/'a.jsonl').read_text());b=json.loads((root/'b.jsonl').read_text())
            self.assertEqual(a['generated_token_ids'],b['generated_token_ids'])


if __name__=='__main__': unittest.main()
