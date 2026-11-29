from tools import pretrain_run_net as pretrain
from tools import finetune_run_net as finetune
from tools import test_run_net as test_net
from tools import zeroshot_run_net as zeroshot
from tools import zeroshot_run_net_meru as zeroshot_meru
from tools import svm_run_net as svm
from utils import parser, dist_utils, misc
from utils.logger import *
from utils.config import *
import time
import os
import torch
from tensorboardX import SummaryWriter


def main():
    # args
    args = parser.get_args()
    # CUDA
    args.use_gpu = torch.cuda.is_available()
    if args.use_gpu:
        torch.backends.cudnn.benchmark = True
    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        args.distributed = False
    else:
        args.distributed = True
        dist_utils.init_dist(args.launcher)
        # re-set gpu_ids with distributed training mode
        _, world_size = dist_utils.get_dist_info()
        args.world_size = world_size
    # logger
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = os.path.join(args.experiment_path, f'{timestamp}.log')
    logger = get_root_logger(log_file=log_file, name=args.log_name)
    # define the tensorboard writer
    if not args.test:
        if args.local_rank == 0:
            train_writer = SummaryWriter(os.path.join(args.tfboard_path, 'train'))
            val_writer = SummaryWriter(os.path.join(args.tfboard_path, 'test'))
        else:
            train_writer = None
            val_writer = None
    # config
    config = get_config(args, logger=logger)
    # inject CLI hyperbolic pretraining switches into config.model (for ReCon_meru)
    if hasattr(config, 'model') and config.model.get('NAME') == 'ReCon_meru':
        use_part = bool(config.model.get('use_part_forward', False))
        use_entail = bool(config.model.get('use_entail_loss', False))
        use_centroid = bool(config.model.get('use_centroid_loss', False))
        if args.use_hyp_loss:
            use_part = True
            use_entail = True
            use_centroid = True
        if args.use_part_forward:
            use_part = True
        if args.no_part_forward:
            use_part = False
        if args.use_entail_loss:
            use_entail = True
        if args.no_entail_loss:
            use_entail = False
        if args.use_centroid_loss:
            use_centroid = True
        if args.no_centroid_loss:
            use_centroid = False

        config.model.use_part_forward = use_part
        config.model.use_entail_loss = use_entail
        config.model.entail_source = args.entail_source
        config.model.entail_weight = args.entail_weight
        config.model.use_centroid_loss = use_centroid
        config.model.centroid_weight = args.centroid_weight
        config.model.centroid_mode = args.centroid_mode
        config.model.centroid_mid_ratio = args.centroid_mid_ratio
        config.model.centroid_scale = list(args.centroid_scale)
        config.model.fast_teacher = bool(config.model.get('fast_teacher', False)) or args.fast_teacher
        config.model.use_orth_loss = bool(config.model.get('use_orth_loss', False)) or args.use_orth_loss
        config.model.orth_weight = args.orth_weight
        config.model.use_contrast_gap_loss = bool(config.model.get('use_contrast_gap_loss', False)) or args.use_contrast_gap_loss
        config.model.contrast_gap_weight = args.contrast_gap_weight
        config.model.use_nltk_loss = bool(config.model.get('use_nltk_loss', False)) or args.use_nltk_loss
        config.model.nltk_weight = args.nltk_weight
        if args.auto_weight != 'none' or 'auto_weight' not in config.model:
            config.model.auto_weight = args.auto_weight
    if getattr(args, 'validate', None) is not None:
        config.validate = args.validate
    if getattr(args, 'max_epoch', None) is not None:
        config.max_epoch = args.max_epoch
        if hasattr(config, 'scheduler') and hasattr(config.scheduler, 'kwargs') and 'epochs' in config.scheduler.kwargs:
            config.scheduler.kwargs.epochs = args.max_epoch
    # batch size
    if args.distributed:
        assert config.total_bs % world_size == 0
        config.dataset.train.others.bs = config.total_bs // world_size
        if config.dataset.get('extra_train'):
            config.dataset.extra_train.others.bs = config.total_bs // world_size
        config.dataset.val.others.bs = config.total_bs // world_size
        if config.dataset.get('test'):
            config.dataset.test.others.bs = config.total_bs // world_size
    else:
        config.dataset.train.others.bs = config.total_bs
        if config.dataset.get('extra_train'):
            config.dataset.extra_train.others.bs = config.total_bs
        if config.dataset.get('extra_val'):
            config.dataset.extra_val.others.bs = config.total_bs
        config.dataset.val.others.bs = config.total_bs
        if config.dataset.get('test'):
            config.dataset.test.others.bs = config.total_bs
            # log
    log_args_to_file(args, 'args', logger=logger)
    log_config_to_file(config, 'config', logger=logger)
    logger.info(f'Distributed training: {args.distributed}')
    # set random seeds
    if args.seed is not None:
        logger.info(f'Set random seed to {args.seed}, '
                    f'deterministic: {args.deterministic}')
        misc.set_random_seed(args.seed + args.local_rank,
                             deterministic=args.deterministic)  # seed + rank, for augmentation
    if args.distributed:
        assert args.local_rank == torch.distributed.get_rank()

    if args.shot != -1:
        config.dataset.train.others.shot = args.shot
        config.dataset.train.others.way = args.way
        config.dataset.train.others.fold = args.fold
        config.dataset.val.others.shot = args.shot
        config.dataset.val.others.way = args.way
        config.dataset.val.others.fold = args.fold

    # run
    if args.test:
        test_net(args, config)
    elif args.zeroshot_meru:
        zeroshot_meru(args, config)
    elif args.zeroshot:
        if hasattr(config, 'modelx'):
            zeroshot_meru(args, config)
        else:
            zeroshot(args, config)
    elif args.svm:
        svm(args, config)
    else:
        if args.finetune_model or args.scratch_model:
            finetune(args, config, train_writer, val_writer)
        else:
            pretrain(args, config, train_writer, val_writer)


if __name__ == '__main__':
    main()
