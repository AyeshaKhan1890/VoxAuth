"""Build the small source/manifest ZIP used by persistent Colab preparation."""
import argparse
from pathlib import Path
import zipfile

FILES=(
    'src/generation/__init__.py','src/generation/prepare.py',
    'data/manifests/generation_train.csv','data/manifests/generation_val.csv',
    'data/manifests/generation_test.csv','data/manifests/speaker_stats_train.csv',
)


def main():
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=root/'artifacts/generation/voxauth_colab_inputs.zip')
    args=parser.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    for name in FILES:
        if not (root/name).is_file():raise FileNotFoundError(name)
    with zipfile.ZipFile(args.output,'w',zipfile.ZIP_STORED) as archive:
        for name in FILES:archive.write(root/name,name)
    print(args.output)


if __name__=='__main__':main()
