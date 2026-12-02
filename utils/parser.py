import os
import argparse
from pathlib import Path


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config',
        default='cfgs/pretrain/base.yaml',
        type=str,
        help='yaml config file')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    # parser.add_argument('--num_workers', type=int, default=200)
    parser.add_argument('--num_workers', type=int, default=8)
    # seed
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    # bn
    parser.add_argument(
        '--sync_bn',
        action='store_true',
        default=False,
        help='whether to use sync bn')
    # some args
    parser.add_argument('--exp_name', type=str, default='default', help='experiment name')
    parser.add_argument('--loss', type=str, default='cd1', help='loss name')
    parser.add_argument('--start_ckpts', type=str, default=None, help='reload used ckpt path')
    parser.add_argument('--ckpts', type=str, default=None, help='test used ckpt path')
    parser.add_argument('--val_freq', type=int, default=1, help='test freq')
    parser.add_argument(
        '--dense_val_start_epoch',
        type=int,
        default=200,
        help='validate every epoch starting from this epoch regardless of val_freq (-1 to disable)')
    parser.add_argument(
        '--vote',
        action='store_true',
        default=False,
        help='vote acc')
    parser.add_argument(
        '--resume',
        action='store_true',
        default=False,
        help='autoresume training (interrupted by accident)')
    parser.add_argument(
        '--svm',
        action='store_true',
        default=False,
        help='svm')
    parser.add_argument(
        '--zeroshot',
        action='store_true',
        default=False,
        help='zero-shot')
    parser.add_argument(
        '--zeroshot_meru',
        action='store_true',
        default=False,
        help='zero-shot using MERU hyperbolic text encoder (runner_zeroshot_meru)')
    parser.add_argument(
        '--test',
        action='store_true',
        default=False,
        help='test mode for certain ckpt')
    parser.add_argument(
        '--finetune_model',
        action='store_true',
        default=False,
        help='finetune modelnet with pretrained weight')
    parser.add_argument(
        '--scratch_model',
        action='store_true',
        default=False,
        help='training modelnet from scratch')
    parser.add_argument(
        '--mode',
        choices=['easy', 'median', 'hard', None],
        default=None,
        help='difficulty mode for shapenet')
    parser.add_argument(
        '--way', type=int, default=-1)
    parser.add_argument(
        '--shot', type=int, default=-1)
    parser.add_argument(
        '--fold', type=int, default=-1)

    # hyperbolic pretraining switches (for ReCon_meru)
    hyp_group = parser.add_argument_group('hyperbolic pretraining options')
    hyp_group.add_argument(
        '--use_hyp_loss',
        action='store_true',
        default=False,
        help='enable full hyperbolic regularization bundle (part forward + entailment + centroid)')
    hyp_group.add_argument(
        '--use_part_forward',
        action='store_true',
        default=False,
        help='enable dual whole->part forward pass and part text alignment (csc_text_part)')
    hyp_group.add_argument(
        '--no_part_forward',
        action='store_true',
        default=False,
        help='disable dual whole->part forward pass (overrides --use_hyp_loss)')
    hyp_group.add_argument(
        '--use_entail_loss',
        action='store_true',
        default=False,
        help='enable hyperbolic entailment cone loss (cal_entail_loss)')
    hyp_group.add_argument(
        '--no_entail_loss',
        action='store_true',
        default=False,
        help='disable hyperbolic entailment cone loss (overrides --use_hyp_loss)')
    hyp_group.add_argument(
        '--entail_source',
        choices=['token', 'feature'],
        default='token',
        help='source embeddings for entailment loss: student token or frozen MERU feature')
    hyp_group.add_argument(
        '--entail_weight',
        type=float,
        default=0.001,
        help='weight multiplier for entailment_loss')
    hyp_group.add_argument(
        '--use_centroid_loss',
        action='store_true',
        default=False,
        help='enable Einstein midpoint centroid regularization (cetroid_loss)')
    hyp_group.add_argument(
        '--no_centroid_loss',
        action='store_true',
        default=False,
        help='disable centroid regularization (overrides --use_hyp_loss)')
    hyp_group.add_argument(
        '--centroid_weight',
        type=float,
        default=0.001,
        help='weight multiplier for cetroid_loss')
    hyp_group.add_argument(
        '--centroid_mode',
        choices=['legacy', 'fixed', 'adaptive', 'mean_radius'],
        default='legacy',
        help='centroid regularization formulation: legacy (original code), '
             'fixed (Lorentz centroid + geodesic radius targets in centroid_scale), '
             'adaptive (Lorentz centroid anchored to frozen MERU teacher centroids), '
             'mean_radius (batch mean origin distance anchored to frozen MERU teacher)')
    hyp_group.add_argument(
        '--centroid_mid_ratio',
        type=float,
        default=0.5,
        help='interpolation ratio in (0, 1) between text and image targets for point clouds in adaptive/mean_radius mode')
    hyp_group.add_argument(
        '--centroid_scale',
        type=float,
        nargs=3,
        default=[1.0, 1.2, 2.0],
        metavar=('INSIDE', 'MID', 'OUTSIDE'),
        help='three target parameters for text, point cloud, and image centroids '
             '(acosh(scale / curv) inputs in legacy mode; direct geodesic radii in fixed mode)')
    hyp_group.add_argument(
        '--fast_teacher',
        action='store_true',
        default=False,
        help='run frozen MERU image/text teacher under no_grad + FP16 autocast (exp_map0 stays FP32)')
    hyp_group.add_argument(
        '--amp',
        action='store_true',
        default=False,
        help='enable BF16 autocast for student backbone during pretraining (Chamfer & hyperbolic ops stay FP32)')
    hyp_group.add_argument(
        '--validate',
        choices=['svm', 'zeroshot', 'none'],
        default=None,
        help='override config.validate during pretraining')
    hyp_group.add_argument(
        '--max_epoch',
        type=int,
        default=None,
        help='override config.max_epoch (and CosLR scheduler epochs) during pretraining')
    hyp_group.add_argument(
        '--use_orth_loss',
        action='store_true',
        default=False,
        help='enable orthogonal centroid regularization (cal_orthogonal_loss)')
    hyp_group.add_argument(
        '--orth_weight',
        type=float,
        default=0.001,
        help='weight multiplier for orth_loss')
    hyp_group.add_argument(
        '--use_contrast_gap_loss',
        action='store_true',
        default=False,
        help='enable exterior-angle modality gap contrastive loss (cal_contrast_with_gap_loss)')
    hyp_group.add_argument(
        '--contrast_gap_weight',
        type=float,
        default=0.0001,
        help='weight multiplier for contrast_with_gap loss')
    hyp_group.add_argument(
        '--use_nltk_loss',
        action='store_true',
        default=False,
        help='enable WordNet path similarity loss (cal_nltk_loss)')
    hyp_group.add_argument(
        '--nltk_weight',
        type=float,
        default=0.00001,
        help='weight multiplier for nltk loss')
    hyp_group.add_argument(
        '--auto_weight',
        choices=['none', 'awl', 'uncertainty'],
        default='none',
        help='multi-task loss aggregation: none (sum), awl (AutomaticWeightedLoss), or uncertainty (calculate_total_loss)')
    hyp_group.add_argument(
        '--eval_hyperbolicity',
        action='store_true',
        default=False,
        help='compute and log Euclidean/Lorentz delta-hyperbolicity every epoch during pretraining')

    args = parser.parse_args()

    if args.test and args.resume:
        raise ValueError(
            '--test and --resume cannot be both activate')

    if args.resume and args.start_ckpts is not None:
        raise ValueError(
            '--resume and --start_ckpts cannot be both activate')

    if args.test and args.ckpts is None:
        raise ValueError(
            'ckpts shouldnt be None while test mode')

    if args.finetune_model and args.ckpts is None:
        print(
            'training from scratch')

    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.test:
        args.exp_name = 'test_' + args.exp_name
    if args.mode is not None:
        args.exp_name = args.exp_name + '_' + args.mode
    args.experiment_path = os.path.join('./experiments', Path(args.config).stem, Path(args.config).parent.stem,
                                        args.exp_name)
    args.tfboard_path = os.path.join('./experiments', Path(args.config).stem, Path(args.config).parent.stem, 'TFBoard',
                                     args.exp_name)
    args.log_name = Path(args.config).stem
    create_experiment_dir(args)
    return args


def create_experiment_dir(args):
    if not os.path.exists(args.experiment_path):
        os.makedirs(args.experiment_path)
        print('Create experiment path successfully at %s' % args.experiment_path)
    if not os.path.exists(args.tfboard_path):
        os.makedirs(args.tfboard_path)
        print('Create TFBoard path successfully at %s' % args.tfboard_path)
