import unittest
from common import balanced,best_epoch
from metrics import visibility

class Contracts(unittest.TestCase):
    def test_selection_and_tie(self):
        rows=[dict(epoch=1,val_AP=.1),dict(epoch=2,val_AP=.2),dict(epoch=3,val_AP=.2)]
        self.assertEqual(best_epoch(rows)['epoch'],2)
        with self.assertRaises(ValueError): best_epoch([dict(epoch=1,val_AP=float('nan'))])
    def test_balance_and_uniqueness(self):
        rows=[dict(video=str(v),id=(v,i)) for v in range(7) for i in range(100)]
        chosen=balanced(rows,256)
        counts=[sum(r['video']==str(v) for r in chosen) for v in range(7)]
        self.assertLessEqual(max(counts)-min(counts),1)
        self.assertEqual(len({r['id'] for r in chosen}),256)
        self.assertEqual(chosen,balanced(rows,256))
    def test_duplicate_prediction_and_resized_bins(self):
        gt=dict(images=[dict(id=1,width=1280,height=720)],annotations=[dict(image_id=1,bbox=[0,0,20,20]),dict(image_id=1,bbox=[50,50,40,40])])
        pred=[dict(image_id=1,bbox=[0,0,20,20],score=.9),dict(image_id=1,bbox=[0,0,20,20],score=.8)]
        r=visibility(gt,pred,640)
        self.assertEqual((r['tp'],r['fp'],r['fn']),(1,1,1))
        self.assertEqual(r['size_bins']['lt16'],dict(gt=1,matched=1,recall=1))
        self.assertEqual(r['size_bins']['16to32']['gt'],1)
        self.assertEqual(visibility(gt,pred,1280)['size_bins']['ge32']['gt'],1)

if __name__=='__main__': unittest.main()
