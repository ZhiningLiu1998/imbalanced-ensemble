"""Test the datasets loader.

Skipped if datasets is not already downloaded to data_home.
"""

# Authors: Guillaume Lemaitre
#          Christos Aridas
# License: MIT

from io import BytesIO
import tarfile

import numpy as np
import pytest
from sklearn.utils._testing import SkipTest

from imbens.datasets import fetch_zenodo_datasets
from imbens.datasets import _zenodo

DATASET_SHAPE = {
    "ecoli": (336, 7),
    "optical_digits": (5620, 64),
    "satimage": (6435, 36),
    "pen_digits": (10992, 16),
    "abalone": (4177, 10),
    "sick_euthyroid": (3163, 42),
    "spectrometer": (531, 93),
    "car_eval_34": (1728, 21),
    "isolet": (7797, 617),
    "us_crime": (1994, 100),
    "yeast_ml8": (2417, 103),
    "scene": (2407, 294),
    "libras_move": (360, 90),
    "thyroid_sick": (3772, 52),
    "coil_2000": (9822, 85),
    "arrhythmia": (452, 278),
    "solar_flare_m0": (1389, 32),
    "oil": (937, 49),
    "car_eval_4": (1728, 21),
    "wine_quality": (4898, 11),
    "letter_img": (20000, 16),
    "yeast_me2": (1484, 8),
    "webpage": (34780, 300),
    "ozone_level": (2536, 72),
    "mammography": (11183, 6),
    "protein_homo": (145751, 74),
    "abalone_19": (4177, 10),
}


def fetch(*args, **kwargs):
    return fetch_zenodo_datasets(*args, download_if_missing=True, **kwargs)


@pytest.mark.xfail
def test_fetch():
    try:
        datasets1 = fetch(shuffle=True, random_state=42)
    except IOError:
        raise SkipTest("Zenodo dataset can not be loaded.")

    datasets2 = fetch(shuffle=True, random_state=37)

    for k in DATASET_SHAPE.keys():

        X1, X2 = datasets1[k].data, datasets2[k].data
        assert DATASET_SHAPE[k] == X1.shape
        assert X1.shape == X2.shape

        y1, y2 = datasets1[k].target, datasets2[k].target
        assert (X1.shape[0],) == y1.shape
        assert (X1.shape[0],) == y2.shape


def test_fetch_filter():
    try:
        datasets1 = fetch(filter_data=tuple([1]), shuffle=True, random_state=42)
    except IOError:
        raise SkipTest("Zenodo dataset can not be loaded.")

    datasets2 = fetch(filter_data=tuple(["ecoli"]), shuffle=True, random_state=37)

    X1, X2 = datasets1["ecoli"].data, datasets2["ecoli"].data
    assert DATASET_SHAPE["ecoli"] == X1.shape
    assert X1.shape == X2.shape

    assert X1.sum() == pytest.approx(X2.sum())

    y1, y2 = datasets1["ecoli"].target, datasets2["ecoli"].target
    assert (X1.shape[0],) == y1.shape
    assert (X1.shape[0],) == y2.shape


@pytest.mark.parametrize(
    "filter_data, err_msg",
    [
        (("rnf",), "is not a dataset available"),
        ((-1,), "dataset with the ID="),
        ((100,), "dataset with the ID="),
        ((1.00,), "value in the tuple"),
    ],
)
def test_fetch_error(filter_data, err_msg):
    with pytest.raises(ValueError, match=err_msg):
        fetch_zenodo_datasets(filter_data=filter_data)


def _dataset_archive(extra_member=None, prefix=""):
    data = BytesIO()
    np.savez(data, data=np.arange(8).reshape(4, 2), label=np.array([0, 0, 0, 1]))
    archive = BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        for name in ("x1data.npz", "x2data.npz"):
            member = tarfile.TarInfo(prefix + name)
            member.size = len(data.getvalue())
            tar.addfile(member, BytesIO(data.getvalue()))
        readme = tarfile.TarInfo(prefix + "README.rst")
        readme.size = len(b"Dataset sources and descriptions")
        tar.addfile(readme, BytesIO(b"Dataset sources and descriptions"))
        if extra_member is not None:
            tar.addfile(extra_member)
    return archive.getvalue()


@pytest.mark.parametrize("prefix", ["", "./"])
def test_fetch_archive_and_cache(tmp_path, monkeypatch, prefix):
    archive = _dataset_archive(prefix=prefix)
    calls = []

    def download(url):
        calls.append(url)
        return BytesIO(archive)

    monkeypatch.setattr(_zenodo, "urlopen", download)
    datasets = fetch_zenodo_datasets(
        data_home=tmp_path, filter_data=("ecoli", "optical_digits")
    )
    np.testing.assert_array_equal(datasets["ecoli"].data, np.arange(8).reshape(4, 2))
    np.testing.assert_array_equal(datasets["ecoli"].target, [0, 0, 0, 1])
    assert (tmp_path / "zenodo" / "README.rst").read_text() == (
        "Dataset sources and descriptions"
    )
    fetch_zenodo_datasets(data_home=tmp_path, filter_data=("ecoli",))
    assert calls == [_zenodo.URL]


@pytest.mark.parametrize(
    "kind", ["parent", "absolute", "symlink", "hardlink", "device", "unexpected"]
)
def test_reject_unsafe_archive(tmp_path, monkeypatch, kind):
    outside = tmp_path / "escaped.npz"
    names = {
        "parent": "../escaped.npz",
        "absolute": str(outside),
        "symlink": "x3data.npz",
        "hardlink": "x3data.npz",
        "device": "x3data.npz",
        "unexpected": "startup.py",
    }
    member = tarfile.TarInfo(names[kind])
    if kind in ("symlink", "hardlink"):
        member.type = tarfile.SYMTYPE if kind == "symlink" else tarfile.LNKTYPE
        member.linkname = "../escaped.npz"
    elif kind == "device":
        member.type = tarfile.CHRTYPE
    archive = _dataset_archive(extra_member=member)
    monkeypatch.setattr(_zenodo, "urlopen", lambda url: BytesIO(archive))
    with pytest.raises(ValueError, match="Unsafe member"):
        fetch_zenodo_datasets(data_home=tmp_path, filter_data=("ecoli",))
    assert not outside.exists()
    assert not (tmp_path / "zenodo" / "x1data.npz").exists()


def test_reject_symlink_cache_destination(tmp_path, monkeypatch):
    outside = tmp_path / "outside.npz"
    outside.write_bytes(b"preserve existing content")
    directory = tmp_path / "zenodo"
    directory.mkdir()
    (directory / "x1data.npz").symlink_to(outside)
    archive = _dataset_archive()
    monkeypatch.setattr(_zenodo, "urlopen", lambda url: BytesIO(archive))
    with pytest.raises(ValueError, match="symbolic link"):
        fetch_zenodo_datasets(data_home=tmp_path, filter_data=("optical_digits",))
    assert outside.read_bytes() == b"preserve existing content"
