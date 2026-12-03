import unittest,sys
from pathlib import Path
sys.path.insert(0,'/home/han123/CFD_AI/scripts/multi_re')
from common import *
class DataIntegrityTests(unittest.TestCase):
    def test_condition_leakage_guards(self):
        for conditions,purpose in [([500],'train'),([300],'train'),([100],'validation'),([1200],'validation')]:
            with self.assertRaises(ValueError):load_dataset(conditions,purpose)
        for re_value in [500,700,1200]:
            with self.assertRaises(ValueError):prepare_one(re_value)
    def test_bilinear_linear_exact_and_no_extrapolation(self):
        x=(np.arange(200)+.5)/200;y=x;X,Y=np.meshgrid(x,y);points=sample_grid(100)
        a=2*X-3*Y+7
        np.testing.assert_allclose(interpolate(x,y,a,points),2*points[:,0]-3*points[:,1]+7,atol=1e-12)
        with self.assertRaises(ValueError):interpolate(x,y,a,sample_grid(400))
        with self.assertRaises(ValueError):interpolate(x[::-1],y,a[:,::-1],points)
    def test_matched_derivatives_and_rotation_sign(self):
        p=sample_grid(100);a=np.column_stack([-p[:,1],p[:,0],np.zeros(len(p))]);div,omega=finite_derivatives(a,100)
        np.testing.assert_allclose(div[2:-2,2:-2],0,atol=1e-12);np.testing.assert_allclose(omega[2:-2,2:-2],2,atol=1e-12)
    def test_metrics_gauge_and_r2(self):
        a=np.arange(100,dtype=float);b=a+1234
        np.testing.assert_allclose(a-a.mean(),b-b.mean(),atol=1e-12)
        m=metrics(a,a);self.assertEqual(m['relative_l2'],0);self.assertEqual(m['r2'],1)
    def test_reuse_re100_preserves_source_and_balance(self):
        source=ROOT/protocol()['source_cases']['100']/'exports/fullfield.csv';before=sha(source)
        metadata=prepare_one(100);X,Y,records=load_dataset([100],'train')
        self.assertEqual(len(X),10000);self.assertEqual(len(Y),10000);self.assertEqual(metadata['native_samples'],40000)
        self.assertEqual(before,sha(source));self.assertLess(abs(Y[:,2].mean()),1e-14)
        np.testing.assert_allclose(X[:,2],2,atol=1e-12)
if __name__=='__main__':unittest.main(verbosity=2)
