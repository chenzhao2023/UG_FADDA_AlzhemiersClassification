# UG - FedDA: Uncertainty - Guided Federated Domain Adaptation for Multi - Center Alzheimer's Disease Detection

## Network

![model.png](model.png)


## Dataset

**Data Structure**:
```
ROOT/dataset
├── ADNI/ 
│   ├── NC
│   ├── AD 
│   ├── MCI
├── AIBL/
├── OASIS/

```

## Dependencies

Install the dependencies using the provided `requirements.txt`:

```
pip install -r requirements.txt
```
### Key Dependencies
- torch>=1.10.0
- monai>=1.0.0
- numpy
- PyYAML
- tqdm
- scikit-image
- scipy
- matplotlib
- tensorboard
- scikit-learn

## Usage

### Training and Validation
Update the `config.py` 
```
    # 目标域ADNI
    SRC1_ROOT = "/dataset/AIBL"
    SRC2_ROOT = "/dataset/OASIS"
    TGT_ROOT = "/dataset/ADNI"

    # 目标域AIBL
    SRC1_ROOT = "/dataset/ADNI"
    SRC2_ROOT = "/dataset/OASIS"
    TGT_ROOT = "/dataset/AIBL"

    # 目标域OASIS
    SRC1_ROOT = "/dataset/ADNI"
    SRC2_ROOT = "/dataset/AIBL"
    TGT_ROOT = "/dataset/OASIS"

```
Update the `main.py` 
```
    MCI VS. AD
    ds_a_full = MRIDataset(cfg.SRC1_ROOT, label_set=['MCI', 'AD'], labeled=True)
    ds_b_full = MRIDataset(cfg.SRC2_ROOT, label_set=['MCI', 'AD'], labeled=True)
    ds_c_full = MRIDataset(cfg.TGT_ROOT,  label_set=['MCI', 'AD'], labeled=True)

    NC VS. AD
    ds_a_full = MRIDataset(cfg.SRC1_ROOT, label_set=['NC', 'AD'], labeled=True)
    ds_b_full = MRIDataset(cfg.SRC2_ROOT, label_set=['NC', 'AD'], labeled=True)
    ds_c_full = MRIDataset(cfg.TGT_ROOT,  label_set=['NC', 'AD'], labeled=True)

    NC VS. MCI
    ds_a_full = MRIDataset(cfg.SRC1_ROOT, label_set=['NC', 'MCI'], labeled=True)
    ds_b_full = MRIDataset(cfg.SRC2_ROOT, label_set=['NC', 'MCI'], labeled=True)
    ds_c_full = MRIDataset(cfg.TGT_ROOT,  label_set=['NC', 'MCI'], labeled=True)

```
Run the training script:
```
python main.py
```

