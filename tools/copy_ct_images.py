"""Copy the 50 Step 4b/6 CT volumes (<case>_0000.nii.gz) to C:\\Ranadi\\data\\images\\.

Run on the LAB PC with any Python 3.8+ (standard library only, nibabel not needed):

    python copy_ct_images.py
    python copy_ct_images.py --source "G:\\My Drive\\Stroke_Segmentation\\Stroke_segmentation\\stroke_ct_work\\nnUNet_raw\\Dataset501_StrokeCT\\imagesTr"
    python copy_ct_images.py --source "%USERPROFILE%\\Downloads"

--source may be:
  * the imagesTr folder seen through Google Drive for Desktop (G:\\My Drive\\... or G:\\Drive Saya\\...),
  * any folder that holds the .nii.gz files loose,
  * any folder that holds .zip files downloaded from Drive (only the 50 needed members are extracted).
Without --source the script searches all drive letters for Google Drive for Desktop, then the
user's Downloads folder.

Every file is checked: exact byte size from the Drive listing (2026-12-18), gzip stream fully
decompressed (CRC check), NIfTI header (sizeof_hdr 348/540) and image shape equal to the mask
shape in selected_cases.csv. Files already present and valid are skipped. Writes go to a
.part file and are renamed only after the checks pass. Exit code 0 only when 50/50 are valid.
"""
import argparse
import gzip
import os
import shutil
import string
import struct
import sys
import zipfile
from pathlib import Path

DEFAULT_DEST = Path(r"C:\Ranadi\data\images")
DRIVE_RELATIVE = Path("Stroke_Segmentation/Stroke_segmentation/stroke_ct_work/nnUNet_raw/Dataset501_StrokeCT/imagesTr")
MY_DRIVE_NAMES = ["My Drive", "Drive Saya", "Meine Ablage"]

# case, Drive file id, byte size on Drive, expected shape (from the GT mask)
MANIFEST_CSV = """\
CPA_1d3587979e10,13lQ_rMfwjUbneuZ5RS5bgpGlPHWe4iV1,25132007,512x512x93
CPA_20d6cacec767,1oDgts_EgWiivdDJRobm7FDjrhGLVvUrV,23902748,512x512x97
CPA_26352d0b9705,1iAOYpPRujKPGfleqHXO-A-CyCfzP7srF,14066442,512x512x63
CPA_31435cb9884b,1SXbnWuC2DPupidzqrb0RZxNvTjEBK4Us,25812641,512x512x102
CPA_36cd5016cd0b,1Fb73Thf_LC6nnlhdQ7xfQOc0gJqA6NNm,25425286,512x512x98
CPA_39068f9b1cae,1ucvaab5Bv_ged4ckLyGAXfV_eOXrxwqJ,32261784,512x512x133
CPA_3edbc6cb3ced,1OklFj1U5klZPdGckOi0clsehE818B6R1,16418365,512x512x69
CPA_72df47bd3eeb,1LXVv1KD6XrltoR4G6TcB00KAat_jOu3B,24267143,512x512x92
CPA_732481ac4afb,1ef3c4gRjdIH4SQJwEOM_OamFdA9ppkdD,29988846,512x512x110
CPA_7525f653153e,1H3ouW0xn066yB2EJo6CIQiiQI9AOOAlW,34694177,512x512x150
CPA_88c822044e79,1uklsMBh5bT-yDfk3fGxuK8lsN0n2nSKk,8078189,512x512x32
CPA_8cc1a9c645f6,1FfJS6yDdSYxu7uA8Gv1Z8JZJHucd_k2p,27776552,512x512x100
CPA_a778dfc57b4b,1W1iCIfjiJ2fRATJvW_zuW_PDQjJxxbT1,26179548,512x512x97
CPA_a89e8a971c8b,1HkJ1Mxy8ZaNoYEoGJCJzLjh5PJxtVsXB,24639366,512x512x92
CPA_addaa750d68a,1U9bSs415PTEMR33R_0gkTBjOhka_ug7o,13567919,512x512x60
CPA_b67954ab50d2,1JgCSkSOUqVldn1SfqGy3OdUw6tz-bqnU,25504459,512x512x94
CPA_bf016de39769,1FhxXbkXDnXfQ9D_EMmsZoUaCR7JTrWdV,16580484,512x512x70
CPA_c285e1e02d56,1qskPOJ7dHBZciT1Rq8BLbcLmzdxPfysJ,33509619,512x512x135
CPA_c2dce0210bf0,1tahlhNqKU1n68zolszASEJ-8prCUPOFO,27152289,512x512x101
CPA_c6fa10358149,1AZYJq93y5lliAEQ5-0t_u2nJpAJuGgp1,16384574,512x512x73
CPA_d05e3bd44f76,1Maw0TbMFGoHOvaISMOTk1kGdZyi4V2TY,25775477,512x512x98
CPA_dad56b3dfc9b,12i6E1W2TOHHvTg4cHWVSFHusKG-MW-Tu,23955286,512x512x93
CPA_e5ce69382c6b,1jghuIYlErztnZDy7G8upTHuiBkRgTyGw,14904795,512x512x64
CPA_edbd58f7373a,1eBlb-iQIXZkcLVNRSDMT_Wlz1k0kMOzk,14927865,512x512x63
CPA_ef4580421341,1GMDyL-TbyiRTy9m14R96W_vvtmHB4bPc,25529012,512x512x102
MBHV_0219ef88_e5c1a31210,1APU9Ai5d4ehRw8wbbBxyWxE2hvHDcWJb,5699598,512x512x31
MBHV_066b1fc2_f937d7bff0,1_CahWUEHG_ipjeBND-7QDN3a6A6SUeov,5780584,512x512x26
MBHV_0a040036_44cc017f8a,1YQXy_IG24RJnnJZ7xGtI-hYLt4bx3WOe,8293004,512x512x38
MBHV_0d0f361b_17542973dc,1IvxuS1DK-cy01w-R-2q2_M8Q8e-LdJ9X,7142059,512x512x36
MBHV_1b5a3933_856868cbfd,1fwgIefmHhmqy-ktFqp290ZzSw3WoDA6h,5864332,512x512x31
MBHV_1c3da1cd_cbb8a2936b,1ljIqcyEQCv2GYyiC_0vAVr46Le6WkNlu,8203490,512x512x32
MBHV_1ea1a5cd_f7ffcd3292,1DW9XfMQtU6EZtmQuOb_Ub4Dng5VY2tAI,6945059,512x512x29
MBHV_5fe1b289_0f30dec3b3,1VX2A6_pDToTi7Fy-SElnyj6AK5QT4OLS,8518408,512x512x36
MBHV_8bb2daac_f1994421cc,1Igi6yueHLN5FcIaTOmtzdedXNWrAwNbZ,6697951,512x512x30
MBH_041e6601_1fa1d20bba,146pem4jr1rL3LlqF6rgDoV4Q7oUibz9u,8018363,512x512x32
MBH_05331dc6_47213b7e2e,1vlKs1WB70VoczWxjpQl3FiHx8P_oRqOb,6416189,512x512x30
MBH_268b38fe_d747ae3ffb,1skNyt_Dds0xHJIah7Y-zj22RVpFVgQGz,8925226,512x512x32
MBH_69e721e0_a6f36605d7,1InaKbHNK5gJgekTGV-v_g4B4DZzWYxyN,7943526,512x512x33
MBH_727c946e_e1fd84171a,1CV7FdqQWtYabYgfxnlYnNCTTCYA9YVgD,4872510,512x512x28
MBH_7d5594ff_cb535d3e8b,1Ma26zhqdQmJYyahb-TkjepHI_MES1AKV,6121776,512x512x30
MBH_8d326f80_87b6843dde,1B6TmY-scqiXPaY1WN6ZyxW-SAlsOFxIG,7849213,512x512x32
MBH_94271e7f_50fb725eb8,1D_8cDfWS6YvZYSRyIjsnhuU1dSzujJMf,6275384,512x512x30
MBH_98450f26_8d66ffdc94,1o3fsnycppCNSJciVZQ8WidYdQR-Dy-Nl,7105511,512x512x32
MBH_a554892c_7d5bccea0e,1o6Ea4fxaktgMDqSaVxibx9D5x0pfKjvG,6777118,512x512x31
MBH_a84354a5_6699da85bb,1uxYEtLXldOBBYRoswmgsGOBiYr3OojAq,6616228,512x512x30
MBH_b1d5d5e8_4cfa36b63f,1_lF84gmFjsTyBYHK7H6lkilecytCDC0y,8486514,512x512x32
MBH_c488fbef_ae4af6dd21,1lX8mnyrGHBg9kaqdfzXzAYRLs2aAG2G9,9578162,512x512x36
MBH_d79fa3ff_90d02c54ba,1at9cfmpZn_tIukO271VWHAHhusYh2lx9,9311115,512x512x34
MBH_d8e67d7d_c182bd8176,1e8Pdjl1GgGYqKxjbuqkFKUvjIKpVKuZt,9308874,512x512x36
MBH_eb093f57_0e2b33b4c9,18j2hVekQBpx-sCr0un-FBNglXIGI6XEd,10379054,512x512x38
"""


def load_manifest():
    manifest = {}
    for line in MANIFEST_CSV.strip().splitlines():
        case, file_id, size, shape = line.split(",")
        manifest[case + "_0000.nii.gz"] = {
            "case": case,
            "file_id": file_id,
            "size": int(size),
            "shape": tuple(int(v) for v in shape.split("x")),
        }
    return manifest


def check_nifti_gz(path, expected):
    """Return '' if the file is valid, else a short reason."""
    size = path.stat().st_size
    if size != expected["size"]:
        return f"size {size} != Drive size {expected['size']}"
    with open(path, "rb") as handle:
        if handle.read(2) != b"\x1f\x8b":
            return "not a gzip file"
    try:
        with gzip.open(path, "rb") as handle:
            header = handle.read(540)
            while handle.read(8 * 1024 * 1024):
                pass
    except (OSError, EOFError, zipfile.BadZipFile) as error:
        return f"gzip stream broken ({error})"
    sizeof_hdr = struct.unpack("<i", header[:4])[0]
    if sizeof_hdr == 348:
        dims = struct.unpack("<8h", header[40:56])
    elif sizeof_hdr == 540:
        dims = struct.unpack("<8q", header[16:80])
    else:
        return f"not a NIfTI header (sizeof_hdr={sizeof_hdr})"
    shape = tuple(int(v) for v in dims[1:1 + dims[0]])[:3]
    if shape != expected["shape"]:
        return f"shape {shape} != mask shape {expected['shape']}"
    return ""


def find_drive_folders():
    candidates = []
    for letter in string.ascii_uppercase:
        root = Path(f"{letter}:\\")
        for my_drive in MY_DRIVE_NAMES:
            folder = root / my_drive / DRIVE_RELATIVE
            try:
                if folder.is_dir():
                    candidates.append(folder)
            except OSError:
                pass
    return candidates


def index_source(folder, needed):
    """Map file name -> ('file', path) or ('zip', zip_path, member) for needed names in folder."""
    found = {}
    for name in needed:
        path = folder / name
        try:
            if path.is_file():
                found[name] = ("file", path)
        except OSError:
            pass
    missing = [name for name in needed if name not in found]
    if missing:
        for zip_path in sorted(folder.glob("*.zip")):
            try:
                with zipfile.ZipFile(zip_path) as archive:
                    for member in archive.namelist():
                        base = member.replace("\\", "/").split("/")[-1]
                        if base in missing and base not in found:
                            found[base] = ("zip", zip_path, member)
            except zipfile.BadZipFile:
                print(f"  skip broken zip: {zip_path.name}")
    return found


def copy_one(entry, part_path):
    if entry[0] == "file":
        shutil.copyfile(entry[1], part_path)
    else:
        with zipfile.ZipFile(entry[1]) as archive, archive.open(entry[2]) as source, open(part_path, "wb") as target:
            shutil.copyfileobj(source, target, 8 * 1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", action="append", help="folder with the .nii.gz files or Drive zips (repeatable)")
    parser.add_argument("--dest", default=str(DEFAULT_DEST))
    parser.add_argument("--masks", default=r"C:\Ranadi\data\masks", help="optional cross-check of case ids")
    args = parser.parse_args()

    manifest = load_manifest()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Target folder: {dest}")
    print(f"Cases in manifest: {len(manifest)}")

    masks_dir = Path(args.masks)
    if masks_dir.is_dir():
        mask_cases = {p.name[:-len(".nii.gz")] for p in masks_dir.glob("*.nii.gz")}
        manifest_cases = {v["case"] for v in manifest.values()}
        if mask_cases and mask_cases != manifest_cases:
            print(f"WARNING: masks folder differs from manifest: only in masks {sorted(mask_cases - manifest_cases)}, "
                  f"only in manifest {sorted(manifest_cases - mask_cases)}")
        else:
            print(f"Masks folder matches manifest ({len(mask_cases)} cases)")

    valid, needed = [], []
    for name, expected in sorted(manifest.items()):
        target = dest / name
        if target.is_file():
            reason = check_nifti_gz(target, expected)
            if not reason:
                valid.append(name)
                continue
            print(f"  existing file invalid, will replace: {name} ({reason})")
        needed.append(name)
    print(f"Already present and valid: {len(valid)}; to copy: {len(needed)}")

    if needed:
        sources = [Path(os.path.expandvars(s)) for s in (args.source or [])]
        if not sources:
            sources = find_drive_folders()
            sources.append(Path.home() / "Downloads")
        failures = {}
        for source in sources:
            if not needed:
                break
            if not source.is_dir():
                print(f"Source not found: {source}")
                continue
            found = index_source(source, needed)
            print(f"Source {source}: {len(found)} of {len(needed)} needed files found")
            for count, name in enumerate(sorted(found), 1):
                entry = found[name]
                part_path = dest / (name + ".part")
                print(f"  [{count}/{len(found)}] {name} ({manifest[name]['size'] / 1e6:.1f} MB) ...", end=" ", flush=True)
                try:
                    copy_one(entry, part_path)
                    reason = check_nifti_gz(part_path, manifest[name])
                except OSError as error:
                    reason = f"copy failed ({error})"
                if reason:
                    print(f"FAILED: {reason}")
                    failures[name] = reason
                    if part_path.exists():
                        part_path.unlink()
                    continue
                os.replace(part_path, dest / name)
                print("ok")
                valid.append(name)
                needed.remove(name)
                failures.pop(name, None)
        for name, reason in failures.items():
            if name in needed:
                print(f"  still invalid: {name}: {reason}")

    print("")
    print(f"RESULT: {len(valid)}/{len(manifest)} CT volumes valid in {dest}")
    if needed:
        print("Missing case ids:")
        for name in needed:
            print(f"  {manifest[name]['case']}  (Drive: https://drive.google.com/file/d/{manifest[name]['file_id']}/view)")
        return 1
    print("All 50 present. You can now run step6_detection_grounding.ipynb.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
