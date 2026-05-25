"""
STEP 1 — Label Diagnostic
Run this FIRST before anything else.
It checks your segmentation files for corruptions, wrong label values,
and all-zero masks that would explain why Dice_WT ≈ 0.

Usage:
    python step1_check_labels.py

Output:
    - Prints a table of label stats for the first 20 patients
    - Flags any problems found
    - Saves a summary to  label_diagnostic.txt
"""

import os
import sys
import numpy as np
import nibabel as nib

# ── Config — edit DATA_ROOT if needed ────────────────────────────────────────
DATA_ROOT  = '/DATA/storage/Group_16/dataset'
TRAIN_DIRS = [
    os.path.join(DATA_ROOT, 'training_data_additional'),
    os.path.join(DATA_ROOT, 'training_data1_v2'),
]
MAX_PATIENTS   = 20      # how many to inspect (set to None for all)
OUTPUT_TXT     = 'label_diagnostic.txt'
# ─────────────────────────────────────────────────────────────────────────────


def find_patients(dirs):
    patients = []
    for root in dirs:
        if not os.path.isdir(root):
            print(f"[MISSING DIR] {root}")
            continue
        for pid in sorted(os.listdir(root)):
            ppath = os.path.join(root, pid)
            seg   = os.path.join(ppath, f"{pid}-seg.nii.gz")
            if os.path.isdir(ppath) and os.path.exists(seg):
                patients.append((pid, ppath))
    return patients


def check_patient(pid, ppath):
    issues = []
    seg_path = os.path.join(ppath, f"{pid}-seg.nii.gz")

    try:
        seg = nib.load(seg_path).get_fdata(dtype=np.float32)
    except Exception as e:
        return {'pid': pid, 'error': str(e), 'issues': ['LOAD_FAILED']}

    unique_vals = np.unique(seg).astype(int).tolist()
    total_vox   = seg.size
    n_bg        = int((seg == 0).sum())
    n_ncr       = int((seg == 1).sum())   # NCR/NET
    n_ed        = int((seg == 2).sum())   # Edema
    n_et        = int((seg == 3).sum())   # ET  (BraTS 2023 uses label 3)

    # Derived regions
    wt_vox = total_vox - n_bg            # all non-background
    tc_vox = n_ncr + n_et                # NCR + ET
    et_vox = n_et

    wt_pct = 100 * wt_vox / total_vox
    tc_pct = 100 * tc_vox / total_vox
    et_pct = 100 * et_vox / total_vox

    # Flag issues
    if wt_vox == 0:
        issues.append('ALL_ZERO_LABEL')
    if 4 in unique_vals and 3 not in unique_vals:
        issues.append('LABEL_4_INSTEAD_OF_3 — dataset may use old BraTS convention')
    if not any(v in unique_vals for v in [1, 2, 3, 4]):
        issues.append('NO_TUMOR_LABELS')
    if wt_pct > 50:
        issues.append(f'HUGE_WT ({wt_pct:.1f}% of volume) — possible label error')

    return {
        'pid'       : pid,
        'shape'     : seg.shape,
        'unique'    : unique_vals,
        'WT_vox'    : wt_vox,
        'TC_vox'    : tc_vox,
        'ET_vox'    : et_vox,
        'WT_%'      : round(wt_pct, 2),
        'TC_%'      : round(tc_pct, 2),
        'ET_%'      : round(et_pct, 2),
        'issues'    : issues,
    }


def main():
    patients = find_patients(TRAIN_DIRS)
    if not patients:
        print("[ERROR] No patients found. Check DATA_ROOT in this script.")
        sys.exit(1)

    total = len(patients)
    sample = patients[:MAX_PATIENTS] if MAX_PATIENTS else patients
    print(f"\nFound {total} patients total. Inspecting {len(sample)}...\n")

    header = (
        f"{'PID':<30} {'Shape':>15}  {'Unique Labels':>20}  "
        f"{'WT%':>6}  {'TC%':>6}  {'ET%':>6}  {'Issues'}"
    )
    print(header)
    print("-" * len(header))

    results      = []
    all_issues   = []
    zero_labels  = []
    label4_cases = []

    for pid, ppath in sample:
        r = check_patient(pid, ppath)
        results.append(r)

        if 'error' in r:
            print(f"{'  ' + r['pid']:<30}  [LOAD ERROR] {r['error']}")
            all_issues.append(r['pid'])
            continue

        issue_str = ', '.join(r['issues']) if r['issues'] else 'OK'
        print(
            f"{'  ' + r['pid']:<30} {str(r['shape']):>15}  "
            f"{str(r['unique']):>20}  "
            f"{r['WT_%']:>6.1f}  {r['TC_%']:>6.1f}  {r['ET_%']:>6.1f}  "
            f"{issue_str}"
        )

        if r['issues']:
            all_issues.append(r['pid'])
        if 'ALL_ZERO_LABEL' in r['issues']:
            zero_labels.append(r['pid'])
        if any('LABEL_4' in i for i in r['issues']):
            label4_cases.append(r['pid'])

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Total patients inspected : {len(sample)}")
    print(f"  Patients with issues     : {len(all_issues)}")
    print(f"  All-zero labels          : {len(zero_labels)}")
    if zero_labels:
        print(f"    → {zero_labels}")
    print(f"  Label-4 instead of 3    : {len(label4_cases)}")

    # Compute mean WT/TC/ET voxel counts across clean patients
    clean = [r for r in results if not r.get('issues') and 'error' not in r]
    if clean:
        avg_wt = np.mean([r['WT_%'] for r in clean])
        avg_tc = np.mean([r['TC_%'] for r in clean])
        avg_et = np.mean([r['ET_%'] for r in clean])
        print(f"\n  Average voxel % (clean patients):")
        print(f"    WT: {avg_wt:.2f}%   TC: {avg_tc:.2f}%   ET: {avg_et:.2f}%")

    # ── Write text output ─────────────────────────────────────────────────────
    with open(OUTPUT_TXT, 'w') as f:
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        for r in results:
            if 'error' in r:
                f.write(f"{r['pid']:<30}  LOAD ERROR: {r['error']}\n")
            else:
                issue_str = ', '.join(r['issues']) if r['issues'] else 'OK'
                f.write(
                    f"{r['pid']:<30} {str(r['shape']):>15}  "
                    f"{str(r['unique']):>20}  "
                    f"{r['WT_%']:>6.1f}  {r['TC_%']:>6.1f}  {r['ET_%']:>6.1f}  "
                    f"{issue_str}\n"
                )
        f.write(f"\nTotal patients: {total}  |  Issues: {len(all_issues)}\n")
        if zero_labels:
            f.write(f"Zero-label patients: {zero_labels}\n")
        if label4_cases:
            f.write(f"Label-4 patients: {label4_cases}\n")

    print(f"\n  Full report saved to: {OUTPUT_TXT}")
    print("\n  NEXT STEP → Run:  python step2_evaluate.py")

    # ── Critical advice ───────────────────────────────────────────────────────
    if label4_cases:
        print("\n  !! CRITICAL FIX NEEDED !!")
        print("  Your dataset uses label value 4 for ET (old BraTS convention).")
        print("  Your dataset.py maps ET = (seg == 3) which would miss all ET voxels.")
        print("  Fix in dataset.py  _load_label():")
        print("    et = (seg == 4).astype(np.float32)   ← change 3 → 4")
        print("    tc = ((seg == 1) | (seg == 4)).astype(np.float32)  ← change 3 → 4")
        print("  Then retrain.")

    if zero_labels:
        print(f"\n  !! WARNING: {len(zero_labels)} patients have all-zero seg files.")
        print("  These are already detected and warned in your dataset.py.")
        print("  They won't cause crashes but will skew your Dice downward.")


if __name__ == '__main__':
    main()
