
import os
import glob
import shutil
import wandb
from view_subsets import make_3dgs_subset
from gaussian_splatting.train import *

import torch
import numpy as np
from torchvision import transforms
from sklearn.metrics import roc_auc_score, precision_recall_curve, roc_curve
from scipy.ndimage import gaussian_filter

# needed for PAD code
from easydict import EasyDict
import yaml

classnames = ["01Gorilla", "02Unicorn", "03Mallard", "04Turtle", "05Whale", "06Bird", "07Owl", "08Sabertooth",
              "09Swan", "10Sheep", "11Pig", "12Zalika", "13Pheonix", "14Elephant", "15Parrot", "16Cat", "17Scorpion",
              "18Obesobeso", "19Bear", "20Puppy"]

pre_parser = ArgumentParser(description="Parameters of the LEGO training run")
pre_parser.add_argument("-k", metavar="K", type=int, help="number of pose estimation steps", default=175)
pre_parser.add_argument("-c", "-classname", metavar="c", type=str, help="current class to run experiments on",
                        default="01Gorilla")
pre_parser.add_argument("-wandb_config", metavar="WC", type=str, help="the wandb config to use", default="None")
pre_parser.add_argument("-p", "-prefix", metavar="pf", type=str, help="prefix for the wandb run name", default="to_delete")
pre_parser.add_argument("-seed", type=int, help="seed for random behavior", default=0)
pre_parser.add_argument("-gauss_iters", type=int, help="number of training iterations for 3DGS", default=30000)
pre_parser.add_argument("-wandb", type=int, help="whether we track with wandb", default=0)
pre_parser.add_argument("-train", type=int, help="whether we train or look for a saved model", default=1)                   
pre_parser.add_argument("-v", type=int, help="verbosity", default=0)                        
pre_parser.add_argument("-data_path", type=str, help="path pointing towards the usable data set", default="MAD-Sim_3dgs/")                        
pre_parser.add_argument("-train_views", type=int, help="number of training views to use (default: all)", default=None)
pre_parser.add_argument("-k_snapshots", type=int, nargs="*", help="intermediate pose estimation steps to save, e.g. 50 100", default=[])
pre_parser.add_argument("-coarse_from", type=str, help="pose cache of a run with the same training views: reuse its coarse poses instead of running LoFTR", default=None)

lego_args = pre_parser.parse_args()

data_base_dir = lego_args.data_path

config = {
    "k" : lego_args.k,
    "classname" : lego_args.c,
    "seed" : lego_args.seed,
    "3dgs_iters" : lego_args.gauss_iters,
    "train_views" : lego_args.train_views,
    "k_snapshots" : lego_args.k_snapshots,
    "coarse_from" : lego_args.coarse_from,
    "prefix" : lego_args.p,
    "wandb" : lego_args.wandb,
    "train" : lego_args.train,
    "data_dir" : data_base_dir,
    "verbose" : lego_args.v != 0
}

projectname = config["prefix"]
if config["wandb"] != 0:
    run = wandb.init(project=projectname, config=config, name=f"{config['prefix']}_{config['classname']}")

data_path = os.path.join(data_base_dir, config["classname"])
result_dir = os.path.join(data_base_dir, f"results_{config['prefix']}_{config['seed']}", config["classname"])
print("saving model to: ", result_dir)
os.makedirs(result_dir, exist_ok=True)

if config["train"] != 0:
    # Se lo splat viene riaddestrato, i risultati della stima della posa salvati dai run precedenti
    # (cartelle pose_cache_k*) sono stati calcolati con lo splat vecchio.
    # Vanno cancellati, altrimenti verrebbero ricaricati.
    for old_cache in glob.glob(os.path.join(result_dir, "pose_cache_k*")):
        shutil.rmtree(old_cache)
        print("rimossa la cache della stima della posa:", old_cache)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()

    # Ablation sulle viste: il 3DGS si addestra su una copia della cartella con meno viste
    data_path = make_3dgs_subset(data_path, config["train_views"])
    # Set up command line argument parser
    training_args = ["-w", "--eval", "-s", data_path, "-m", result_dir, "--iterations", str(config["3dgs_iters"]), "--sh_degree", "0"]
    print("training args: ", training_args)
    parser = ArgumentParser(description="3DGS Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, config["3dgs_iters"]])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[config["3dgs_iters"]])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(training_args)
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet, config["seed"])
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations,
             args.checkpoint_iterations, args.start_checkpoint, args.debug_from)
    end.record()
    torch.cuda.synchronize()
    train_time_millis = start.elapsed_time(end)
    
    if config["wandb"] != 0:
        wandb.log({
            "train_seconds" : train_time_millis / 1000
        })
        
else:
    if config["wandb"] != 0:
        wandb.log({
            "train_seconds" : 0
        })
    print("skipping training!")
    
from pose_estimation import main_pose_estimation
from utils_pose_est import ModelHelper, update_config
from aupro import calculate_au_pro_au_roc


test_images, reference_images, all_labels, gt_masks, times = main_pose_estimation(cur_class=config["classname"],
                                                                                  model_dir_location=result_dir,
                                                                                  k=config["k"], verbose=config["verbose"],
                                                                                  data_dir=None, gauss_iters=config["3dgs_iters"], 
                                                                                  train_views=config["train_views"],
                                                                                  snapshots=config["k_snapshots"],
                                                                                  coarse_from=config["coarse_from"])

if config["wandb"] != 0:
    my_data = [[i, times[i]] for i in range(len(times))]
    columns = ["index", "time_millis"]
    cur_table = wandb.Table(data=my_data, columns=columns)
    wandb.log({"time_millis": cur_table})


with open("PAD_utils/config_effnet.yaml") as f:
    mad_config = EasyDict(yaml.load(f, Loader=yaml.FullLoader))
mad_config = update_config(mad_config)
model = ModelHelper(mad_config.net)
model.eval()
model.cuda()


# evaluation Code taken from PAD/MAD data set paper at https://github.com/EricLee0224/PAD
criterion = torch.nn.MSELoss(reduction='none')
tf_img = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

tf_mask = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(224, interpolation=transforms.InterpolationMode.NEAREST),
    ])

test_imgs = list()
score_map_list=list()
scores=list()
pred_list=list()
recon_imgs=list()
with torch.no_grad():
    for i in range(len(test_images)):
        ref=tf_img(reference_images[i]).unsqueeze(0).cuda()
        rgb=tf_img(test_images[i]).unsqueeze(0).cuda()
        ref_feature=model(ref)
        rgb_feature=model(rgb)
        score = criterion(ref, rgb).sum(1, keepdim=True)
        for i in range(len(ref_feature)):
            s_act = ref_feature[i]
            mse_loss = criterion(s_act, rgb_feature[i]).sum(1, keepdim=True)
            score += torch.nn.functional.interpolate(mse_loss, size=224, mode='bilinear', align_corners=False)

        score = score.squeeze(1).cpu().numpy()
        for i in range(score.shape[0]):
            score[i] = gaussian_filter(score[i], sigma=4)
        recon_imgs.extend(rgb.cpu().numpy())
        test_imgs.extend(ref.cpu().numpy())
        scores.append(score)

scores = np.asarray(scores).squeeze()
max_anomaly_score = scores.max()
min_anomaly_score = scores.min()
scores = (scores - min_anomaly_score) / (max_anomaly_score - min_anomaly_score)
gt_mask = np.concatenate([np.asarray(tf_mask(a))[None,...] for a in gt_masks], axis=0)
# Le maschere arrivano come array di float compresi tra 0 e 1.
# Le versioni recenti di torchvision, in ToPILImage, moltiplicano gli array float per 255 (le vecchie no).
# In questo modo la maschera assume valori compresi tra 0 e 255 e precision_recall_curve si ferma con un errore.
# Per evitare l'errore è necessario riportare la maschera a valori compresi tra 0 e 1.
gt_mask = (gt_mask > 0).astype(np.uint8)
precision, recall, thresholds = precision_recall_curve(gt_mask.flatten(), scores.flatten())
a = 2 * precision * recall
b = precision + recall
f1 = np.divide(a, b, out=np.zeros_like(a), where=b != 0)
threshold = thresholds[np.argmax(f1)]

fpr, tpr, _ = roc_curve(gt_mask.flatten(), scores.flatten())
per_pixel_rocauc = roc_auc_score(gt_mask.flatten(), scores.flatten())
print('pixel ROCAUC: %.3f' % (per_pixel_rocauc))

au_pro, au_roc, pro_curve, roc_curve = calculate_au_pro_au_roc(gt_mask, scores)
print(f"aupro: {au_pro}. and other au_roc: {au_roc}")

img_scores = scores.reshape(scores.shape[0], -1).max(axis=1)
gt_list_isano = np.asarray(all_labels) != 0
img_roc_auc = roc_auc_score(gt_list_isano, img_scores)
print('image ROCAUC: %.3f' % (img_roc_auc))


# ---- Saving the anomaly map, scores and labels (for the figures, analysis, and Part 3) ----
from utils_pose_est import DefectDataset

# same arguments used in pose_estimation.py
test_names = DefectDataset("MAD-Sim/", config["classname"], "test", True, True).images
assert len(test_names) == len(scores) == len(all_labels), \
    f"{len(test_names)} names, {len(scores)} maps, {len(all_labels)} labels"

out_path = os.path.join(result_dir, "anomaly_maps.npz")
np.savez_compressed(
    out_path,
    names=np.asarray(test_names),                      # path of every test image
    labels=np.asarray(all_labels, dtype=np.int8),      # 0 good, 1 Burrs, 2 Missing, 3 Stains
    scores=scores.astype(np.float32),                  # (N, 224, 224) anomaly map in [0, 1]
    img_scores=img_scores.astype(np.float32),          # (N,) max of each map
    gt_masks=gt_mask.astype(np.uint8),                 # (N, 224, 224) masks 0/1
    score_min=min_anomaly_score,                       # to return to the unnormalized values
    score_max=max_anomaly_score,
    image_auroc=img_roc_auc,
    pixel_auroc=per_pixel_rocauc,
    aupro=au_pro,
)
print(f"anomaly map saved in {out_path}")

if config["wandb"] != 0:
    wandb.log({
        "avg_time" : np.mean(times),
        "pixel_roc" : per_pixel_rocauc,
        "image_roc" : img_roc_auc,
        "aupro" : au_pro
    })


