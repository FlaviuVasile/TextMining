import unittest,torch,json
from guard import P,docs,body
from attention import compute
from phrases import align,rank,unique,suppress_nested
from metrics import semantic,paired,exact,oracle,np

class Checks(unittest.TestCase):
    def test_assignment(self):
        sim=np.array([[1,.7],[.7,.6]])
        self.assertEqual(semantic(sim)['0.7']['hits'],2)
        self.assertEqual(semantic(np.eye(10))['0.8']['F1'],1)
        self.assertEqual(semantic(np.ones((2,1)))['0.6']['hits'],1)
        self.assertEqual(semantic(np.empty((0,0)))['0.8']['hits'],0)
    def test_empty(self):
        self.assertEqual(rank([],[]),[])
        self.assertEqual(exact([],[],5)['F1'],0)
        self.assertFalse(compute([torch.eye(4)[None,None]],[])['dynamic'].any())
    def test_repeated(self):
        p=body(docs()[0]).split()[0]
        self.assertEqual(unique([p,p.lower()]),[p])
        self.assertEqual(rank([(p,0,1,1,2)]*2,[2,4]),[(p,3)])
        self.assertEqual(oracle([p,p],[p],5),(1,1/3))
    def test_truncation(self):
        r=json.loads(P('one_predictions.json').read_bytes())[0]
        p,a,b,i,j=r['native']['items'][-1]
        offsets=r['offsets'][:i]+[[0,0]]
        kept,lost=align({p:[(a,b)]},offsets)
        self.assertFalse(kept)
        self.assertEqual(lost[0][-1],'truncated')
    def test_pairs(self):
        self.assertEqual(paired({'same':[0.,0.]})['same']['Holm'],1)
    def test_saved(self):
        r=json.loads(P('pilot_predictions.json').read_bytes())
        self.assertEqual([x['id'] for x in r],[d['id'] for d in docs()])
        for x in r:
            for name in ('shared','native'):
                for v in x[name]['results'].values():
                    self.assertEqual(v['tokens'][0],0)
                    self.assertEqual(v['tokens'][-1],0)
                    self.assertEqual(len(v['occurrences']),len(x[name]['items']))
                    self.assertTrue(np.isfinite(v['tokens']).all())
if __name__=='__main__': unittest.main(argv=['tests'],verbosity=2)
