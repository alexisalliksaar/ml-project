# Machine learning project

Course notebooks for the Playground Series S6E8 classification task. Training data is already in `saved_data/original/`.

The notebooks were written in Google Colab on Python 3.13. This repo keeps only the packages those notebooks import, pinned to the same versions.

The main working notebook containing the raw implementation and exploratory analysis can be found here: https://colab.research.google.com/drive/1smQAGpgXqSkFXD6l44tejDVlCycNykt_?usp=sharing

Other notebooks are available in `notebooks/`.


## Setup

- Python 3.12 or 3.13. Use 3.13 if you want the same interpreter as Colab. `numpy` and `xgboost` in `requirements.txt` do not support older Python.
- On Windows, install Python from [python.org](https://www.python.org/downloads/) and tick **Add python.exe to PATH**.

Check that the terminal can see it:

```powershell
python --version
```

## Set up a virtual environment

From the project folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### PyCharm

1. **File → Settings → Project → Python Interpreter → Add Interpreter → Add Local Interpreter**.
2. Choose **Existing** and select `.venv\Scripts\python.exe`.
3. Open a notebook and pick that interpreter as the kernel.

