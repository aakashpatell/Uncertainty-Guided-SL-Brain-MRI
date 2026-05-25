# Copyright 2020 - 2022 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import torch
import random
from monai.transforms import MapTransform

class RandDropModalitiesd(MapTransform):
    def __init__(self, keys, prob=1.0):
        super().__init__(keys)
        self.prob = prob

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            # Save clean original image for ground truth
            d["label_reconstruction"] = d[key].clone() if hasattr(d[key], 'clone') else torch.tensor(d[key])
            
            # Randomly drop modalities
            if random.random() < self.prob:
                num_modalities = d[key].shape[0]
                num_drop = random.randint(1, num_modalities - 1)
                drop_indices = random.sample(range(num_modalities), num_drop)
                
                for idx in drop_indices:
                    d[key][idx] = 0.0
        return d

import timm.data
from monai.data import (
    DataLoader,
    Dataset,
    DistributedSampler,
    load_decathlon_datalist,
)
from monai.transforms import (
    AddChanneld,
    Compose,
    LoadImaged,
    Orientationd,
    RandSpatialCropSamplesd,
    CenterSpatialCropd,
    ScaleIntensityRanged,
    SpatialPadd,
    ToTensord,
)
from monai.data.utils import list_data_collate

try:
    from utils import dataset_in_memory
except ImportError:
    dataset_in_memory = None


def get_loader(args):
    json_path = "./jsons/dataset_BraTS.json"
    
    datalist_i = load_decathlon_datalist(json_path, True, "training")
    datalist = [{"image": item["image"]} for item in datalist_i]

    print("Dataset all training: number of data: {}".format(len(datalist)))

    # Validation split from JSON
    datalist_val_i = load_decathlon_datalist(json_path, True, "validation")
    datalist_val = [{"image": item["image"]} for item in datalist_val_i]

    print("Dataset validation: number of data: {}".format(len(datalist_val)))

    train_transforms = Compose(
        [
            LoadImaged(keys=["image"]),
            # We removed AddChanneld because BraTS list of files loads natively as 4D.
            Orientationd(keys=["image"], axcodes="RAS"),
            ScaleIntensityRanged(
                keys=["image"],
                a_min=args.a_min,
                a_max=args.a_max,
                b_min=args.b_min,
                b_max=args.b_max,
                clip=True,
            ),
            SpatialPadd(
                keys="image", spatial_size=[args.roi_x, args.roi_y, args.roi_z]
            ),
            RandSpatialCropSamplesd(
                keys=["image"],
                roi_size=[args.roi_x, args.roi_y, args.roi_z],
                num_samples=args.sw_batch_size,
                random_center=True,
                random_size=False,
            ),
            RandDropModalitiesd(keys=["image"], prob=1.0),
            ToTensord(keys=["image"]),
        ]
    )

    # Deterministic / minimal transforms for validation (no random dropping)
    val_transforms = Compose(
        [
            LoadImaged(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            ScaleIntensityRanged(
                keys=["image"],
                a_min=args.a_min,
                a_max=args.a_max,
                b_min=args.b_min,
                b_max=args.b_max,
                clip=True,
            ),
            SpatialPadd(keys="image", spatial_size=[args.roi_x, args.roi_y, args.roi_z]),
            # Crop to the same ROI as training (center crop) to ensure consistent shapes
            CenterSpatialCropd(keys=["image"], roi_size=[args.roi_x, args.roi_y, args.roi_z]),
            # Use deterministic drop with prob=0.0 to create label_reconstruction
            RandDropModalitiesd(keys=["image"], prob=0.0),
            ToTensord(keys=["image"]),
        ]
    )

    if args.use_normal_dataset:
        train_ds = Dataset(data=datalist, transform=train_transforms)
    else:
        train_ds = dataset_in_memory.CachedDataset(
            data=datalist,
            transform=train_transforms,
            dataset_name="pretrain_train",
            hosts=[
                {"host": "localhost", "port": str(port)}
                for port in args.redis_ports
            ],
            cluster_mode=True,        ###for distributed caching across multiple Redis instances, which is useful for large-scale pretraining with large datasets
            capacity_per_node=200 * 1024 * 1024 * 1024,
            writer_buffer_size=0,  # Disable write buffer
        )

    if args.distributed:
        train_sampler = DistributedSampler(
            dataset=train_ds, even_divisible=True, shuffle=True
        )
    else:
        train_sampler = None
    loader_class = DataLoader
    if not args.nouse_multi_epochs_loader:
        loader_class = timm.data.loader.MultiEpochsDataLoader
    train_loader = loader_class(
        train_ds,
        batch_size=args.batch_size,
        num_workers=args.workers,
        sampler=train_sampler,
        drop_last=True,
        collate_fn=list_data_collate,
    )

    # Build validation dataset/loader
    if args.use_normal_dataset:
        val_ds = Dataset(data=datalist_val, transform=val_transforms)
    else:
        val_ds = dataset_in_memory.CachedDataset(
            data=datalist_val,
            transform=val_transforms,
            dataset_name="pretrain_val",
            hosts=[
                {"host": "localhost", "port": str(port)}
                for port in args.redis_ports
            ],
            cluster_mode=True,
            capacity_per_node=200 * 1024 * 1024 * 1024,
            writer_buffer_size=0,
        )

    val_loader = loader_class(
        val_ds,
        batch_size=args.batch_size,
        num_workers=args.workers,
        sampler=None,
        drop_last=False,
        collate_fn=list_data_collate,
    )

    return train_loader, val_loader
