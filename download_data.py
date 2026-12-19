"""Download the public PhysioNet 2012 set A archive."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

from tsfa.data import ARCHIVE

URL = 'https://physionet.org/files/challenge-2012/1.0.0/set-a.zip'

if __name__ == '__main__':
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(ARCHIVE) + '.part')
    try:
        urlretrieve(URL, temporary)
        with ZipFile(temporary) as archive:
            if archive.testzip() is not None or 'set-a/' not in archive.namelist():
                raise ValueError('Invalid dataset archive')
        temporary.replace(ARCHIVE)
        print(f'Saved {ARCHIVE}')
    finally:
        temporary.unlink(missing_ok=True)
