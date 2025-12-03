
### Validation
Update the `test` 
```

    先在config.py选择数据路径
    
    目标域ADNI
    SRC1_ROOT = "/dataset/AIBL"
    SRC2_ROOT = "/dataset/OASIS"
    TGT_ROOT = "/dataset/ADNI"

    目标域AIBL
    SRC1_ROOT = "/dataset/ADNI"
    SRC2_ROOT = "/dataset/OASIS"
    TGT_ROOT = "/dataset/AIBL"
    
    目标域OASIS
    SRC1_ROOT = "/dataset/ADNI"
    SRC2_ROOT = "/dataset/AIBL"
    TGT_ROOT = "/dataset/OASIS"
    
    在test文件下面的main.py进行测试
    
    更换模型权重的路径
    pth_style = 'C:/Users/JZY/Desktop/代码总结/UG-FedDA/OASIS/checkpoints_OASIS_CN_VS_MCI第五次/style_alignment.pth'
    pth_class = 'C:/Users/JZY/Desktop/代码总结/UG-FedDA/OASIS/checkpoints_OASIS_CN_VS_MCI第五次/class_alignment_best.pth'
    
    
    选择目标域，更换对应的路径
    OASIS
    SRC1_ROOT = "C:/Users/JZY/Desktop/代码总结/UG-FedDA/dataset/AIBL"
    SRC2_ROOT = "C:/Users/JZY/Desktop/代码总结/UG-FedDA/dataset/ADNI"
    TGT_ROOT = "C:/Users/JZY/Desktop/代码总结/UG-FedDA/dataset/OASIS"
    AIBL
    SRC1_ROOT = "C:/Users/JZY/Desktop/代码总结/UG-FedDA/dataset/OASIS"
    SRC2_ROOT = "C:/Users/JZY/Desktop/代码总结/UG-FedDA/dataset/ADNI"
    TGT_ROOT = "C:/Users/JZY/Desktop/代码总结/UG-FedDA/dataset/AIBL"
    ADNI
    SRC1_ROOT = "C:/Users/JZY/Desktop/代码总结/UG-FedDA/dataset/AIBL"
    SRC2_ROOT = "C:/Users/JZY/Desktop/代码总结/UG-FedDA/dataset/OASIS"
    TGT_ROOT = "C:/Users/JZY/Desktop/代码总结/UG-FedDA/dataset/ADNI"
    
    
    选择对应任务
    ds_a_full = MRIDataset(cfg.SRC1_ROOT, label_set=['MCI', 'AD'], labeled=True)
    ds_b_full = MRIDataset(cfg.SRC2_ROOT, label_set=['MCI', 'AD'], labeled=True)
    ds_c_full = MRIDataset(cfg.TGT_ROOT,  label_set=['MCI', 'AD'], labeled=True)


    ds_a_full = MRIDataset(cfg.SRC1_ROOT, label_set=['NC', 'AD'], labeled=True)
    ds_b_full = MRIDataset(cfg.SRC2_ROOT, label_set=['NC', 'AD'], labeled=True)
    ds_c_full = MRIDataset(cfg.TGT_ROOT,  label_set=['NC', 'AD'], labeled=True)


    ds_a_full = MRIDataset(cfg.SRC1_ROOT, label_set=['NC', 'MCI'], labeled=True)
    ds_b_full = MRIDataset(cfg.SRC2_ROOT, label_set=['NC', 'MCI'], labeled=True)
    ds_c_full = MRIDataset(cfg.TGT_ROOT,  label_set=['NC', 'MCI'], labeled=True)
    
    例如
    ADNI文件下面的“checkpoints_ADNI_AD_VS_MCI第一次”，选择ADNI为目标域的数据轮径组合，再选择label_set = ['MCI', 'AD']

```


