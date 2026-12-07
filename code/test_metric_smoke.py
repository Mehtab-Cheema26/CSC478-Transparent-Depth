"""Offline guards for corrected inputs, persistent arrays and control comparisons."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
import anchord_control as ac
from common import metrics
from metric_run_support import CONDITIONS, keep_npz, output_path, validate_inputs, validate_selection

spec = importlib.util.spec_from_file_location("metric_controls",Path(__file__).with_name("40_check_metric_smoke.py"))
controls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controls)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.frames = [dict(scene=s,idx=i,cam=c) for s,i,c in ((98,0,1),(94,90,2),(41,216,1),(41,216,2))]

    def test_fixed_selection_and_conditions(self):
        self.assertEqual(validate_selection(self.frames,[0,1],CONDITIONS),self.frames)

    def test_foreign_or_duplicate_frame_is_rejected(self):
        for replacement in (dict(scene=42,idx=0,cam=1),self.frames[1]):
            rows = [replacement,*self.frames[1:]]
            with self.assertRaises(ValueError): validate_selection(rows,[0,1],CONDITIONS)

    def test_full_pilot_seeds_and_changed_masks_are_rejected(self):
        with self.assertRaises(ValueError): validate_selection(self.frames,[0,1,2],CONDITIONS)
        with self.assertRaises(ValueError): validate_selection(self.frames,[0,0],CONDITIONS)
        with self.assertRaises(ValueError): validate_selection(self.frames,[0,1],(*CONDITIONS[:2],"G:other"))

    def test_output_cannot_escape_new_namespace(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(output_path(folder,"controls/reference").is_relative_to(Path(folder).resolve()))
            for name in ("", "../../old_results", str(Path(folder).resolve()/"outside")):
                with self.assertRaises(ValueError): output_path(folder,name)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root/"data"
        self.frame = dict(scene=41,idx=216,cam=2)
        self.key = "41_216_2"
        self.folder = self.data/"scene41/216"
        self.folder.mkdir(parents=True)
        shape = (720,1280)
        depth = np.full(shape,2320,np.uint16)
        mask = np.zeros(shape,np.uint8)
        mask[100:110,100:110] = 255
        for name,array in (("rgb2.png",np.zeros((*shape,3),np.uint8)),("depth2.png",depth),
                           ("depth2-gt.png",depth),("depth2-gt-mask.png",mask)):
            cv2.imwrite(str(self.folder/name),array)
        self.cache = self.root/"cache"
        (self.cache/"DA3MONO-LARGE").mkdir(parents=True)
        self.cache_file = self.cache/"DA3MONO-LARGE"/(self.key+"_s1.0.npy")
        np.save(self.cache_file,np.ones(shape,np.float32))
        mask_dir = self.root/"masks/gdino_sam2_glass_dilate3"
        mask_dir.mkdir(parents=True)
        self.mask_file = mask_dir/(self.key+".png")
        cv2.imwrite(str(self.mask_file),mask)
        row = {name:ac.digest_file(self.folder/name) for name in ("depth2.png","depth2-gt.png","depth2-gt-mask.png")}
        row.update(da3_cache=ac.digest_file(self.cache_file))
        row["mask:gdino_sam2_glass_dilate3"] = ac.digest_file(self.mask_file)
        self.baseline = {self.key:row}

    def validate(self):
        return validate_inputs(self.root,[self.data],self.cache,[self.frame],self.baseline)

    def test_verified_inputs_have_corrected_sensor_fingerprint(self):
        inventory,_ = self.validate()
        expected = np.full((720,1280),np.float32(2320)/4000,np.float32)
        self.assertEqual(inventory[self.key]["corrected_sensor_sha256"],ac.describe_input("corrected_sensor",expected)["corrected_sensor_sha256"])

    def test_changed_raw_depth_is_rejected(self):
        cv2.imwrite(str(self.folder/"depth2.png"),np.full((720,1280),2321,np.uint16))
        with self.assertRaisesRegex(ValueError,"Raw input changed"): self.validate()

    def test_changed_cache_is_rejected(self):
        np.save(self.cache_file,np.full((720,1280),2,np.float32))
        with self.assertRaisesRegex(ValueError,"Prior changed"): self.validate()

    def test_wrong_prior_dtype_is_rejected_even_with_matching_hash(self):
        np.save(self.cache_file,np.ones((720,1280),np.float64))
        self.baseline[self.key]["da3_cache"] = ac.digest_file(self.cache_file)
        with self.assertRaisesRegex(ValueError,"Invalid full-resolution prior"): self.validate()

    def test_nonbinary_mask_is_rejected_even_with_matching_hash(self):
        cv2.imwrite(str(self.mask_file),np.full((720,1280),127,np.uint8))
        self.baseline[self.key]["mask:gdino_sam2_glass_dilate3"] = ac.digest_file(self.mask_file)
        with self.assertRaisesRegex(ValueError,"Invalid binary prediction"): self.validate()


class ArrayAndComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make_pass(self,name,depth=None,seed=0):
        folder = self.root/name
        folder.mkdir()
        truth = np.ones((2,2),np.float32)
        region = np.array([[True,False],[False,True]])
        prediction = truth.copy() if depth is None else depth
        bundle = "frames/test.npz"
        mask = np.array([[True,False],[False,False]])
        bhash = keep_npz(folder/bundle,sensor_m=truth,reference_m=truth,reference_mask=region,
                         predicted_mask=mask,relative_prior=truth)
        dhash = keep_npz(folder/"depth/test.npz",depth=prediction)
        row = dict(scene=41,idx=216,cam=1,seed=seed,condition="F",key=[1,2],init_s=1.,init_b=0.,
                   **ac.describe_input("sensor",truth),**ac.describe_input("mde",truth),
                   **metrics(prediction,truth,region),cov=1.,depth_file="depth/test.npz",depth_file_sha256=dhash,
                   input_bundle=bundle,input_bundle_sha256=bhash)
        (folder/"rows.jsonl").write_text(json.dumps(row)+"\n")
        return folder,row

    def test_saved_arrays_reproduce_metrics(self):
        folder,_ = self.make_pass("reference")
        controls.check_saved_metrics(folder,controls.read_pass(folder))

    def test_array_resume_rejects_changed_values_or_dtype(self):
        path = self.root/"keep.npz"
        keep_npz(path,x=np.array([1,np.nan],np.float32))
        checksum = ac.digest_file(path)
        keep_npz(path,x=np.array([1,np.nan],np.float32))
        self.assertEqual(checksum,ac.digest_file(path))
        for changed in (np.array([2,np.nan],np.float32),np.array([1,np.nan],np.float64)):
            with self.assertRaises(ValueError): keep_npz(path,x=changed)
        self.assertEqual(checksum,ac.digest_file(path))

    def test_repeat_comparison_passes_matching_arrays(self):
        first,_ = self.make_pass("reference")
        second,_ = self.make_pass("repeat")
        self.assertTrue(all(row["passed"] for row in controls.compare_passes(first,second)))

    def test_mae_tolerance_can_fail_below_pixel_tolerance(self):
        first,_ = self.make_pass("reference")
        second,_ = self.make_pass("repeat",np.full((2,2),1.0005,np.float32))
        result = controls.compare_passes(first,second)[0]
        self.assertLess(result["max_abs_m"],ac.PIXEL_TOL_M)
        self.assertFalse(result["passed"])

    def test_pixel_tolerance_can_fail_despite_unchanged_glass_mae(self):
        first,_ = self.make_pass("reference")
        changed = np.ones((2,2),np.float32)
        changed[0,1] = 1.002
        second,_ = self.make_pass("repeat",changed)
        result = controls.compare_passes(first,second)[0]
        self.assertEqual(result["mae_diff_m"],0)
        self.assertFalse(result["passed"])

    def test_foreign_seed_cannot_replace_missing_seed(self):
        first,_ = self.make_pass("reference")
        second,_ = self.make_pass("repeat",seed=1)
        with self.assertRaises(ValueError): controls.compare_passes(first,second)

    def test_modified_depth_file_is_detected(self):
        folder,_ = self.make_pass("reference")
        with (folder/"depth/test.npz").open("ab") as stream: stream.write(b'changed')
        with self.assertRaises(ValueError): controls.check_saved_metrics(folder,controls.read_pass(folder))

    def test_wrong_recorded_score_is_detected(self):
        folder,row = self.make_pass("reference")
        row["mae"] = .1
        (folder/"rows.jsonl").write_text(json.dumps(row)+"\n")
        with self.assertRaises(ValueError): controls.check_saved_metrics(folder,controls.read_pass(folder))

    def test_wrong_masked_model_input_is_detected(self):
        folder,row = self.make_pass("reference")
        row["condition"] = "G:gdino_sam2_glass_dilate3"
        (folder/"rows.jsonl").write_text(json.dumps(row)+"\n")
        with self.assertRaises(ValueError): controls.check_saved_metrics(folder,controls.read_pass(folder))


if __name__ == "__main__":
    unittest.main()
