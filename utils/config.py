import configargparse

def config_parser():
    parser = configargparse.ArgumentParser()
    parser.add_argument('--config_file', is_config_file=True, help='path to configuriations')

    # Data args
    parser.add_argument('--datapath', type=str, default="datasets/processed", help='Path to data')
    parser.add_argument('--data', type=str, default="industry", help='name of data')
    parser.add_argument('--patch_len', type=int, default=8, help='patch length')
    parser.add_argument('--min_length', type=int, default=21, help='min length of input')
    parser.add_argument('--max_length', type=int, default=512, help='max length of input')
    parser.add_argument('--n_levels', type=int ,default=6, help='number of levels')
    parser.add_argument('--uni', type=int, default=1, help='is univariate?')
    parser.add_argument('--num_variable', type=int, default=1, help='number of variable')

    # Model args
    parser.add_argument('--task', type=str, default='classification', help='Task of model')
    parser.add_argument('--d_model', type=int, default=128, help='Latent Dimension')
    parser.add_argument("--dropout_list", type=int, default=[0.1, 0.1, 0.2], help='MLP Dropout')
    parser.add_argument('--latent_dim', type=int, default=64, help='latent dim')
    parser.add_argument('--hidden_dim', type=int, default=[32, 64, 128],
                        help='hidden layer dimension')
    parser.add_argument('--backbone_network', type=str, default='tst', help='Backbone Network')
    parser.add_argument('--num_classes', type=int, default=1, help='number of classes')
    
    # PatchTST args
    parser.add_argument('--pn_layers', type=int, default=3, help='number of Transformer layers')
    parser.add_argument('--pn_heads', type=int, default=16, help='number of Transformer heads')
    parser.add_argument('--pd_ff', type=int, default=512, help='Transformer MLP dimension')
    parser.add_argument('--mask_ratio', type=float, default=0.4, help='masking ratio')
    parser.add_argument('--mask_scheme', type=str, default='mask_token', help='Masking scheme')
    parser.add_argument('--use_rope', action='store_true', help='Use RoPE as PE')

    # Variable args
    parser.add_argument('--vn_layers', type=int, default=3, help='number of Transformer layers')
    parser.add_argument('--vn_heads', type=int, default=16, help='number of Transformer heads')
    parser.add_argument('--vd_ff', type=int, default=512, help='Transformer MLP dimension')
    parser.add_argument('--pool_layers', type=int, default=1, help='number of layers in pool head')
    parser.add_argument('--num_neg', type=int, default=30, help='number of negative samples')
    parser.add_argument('--finetune_var', action='store_true', help='Whether to finetune variable embeddings')
    parser.add_argument('--prompt_dim', type=int, default=128, help='prompt dimension')

    # Classificaion args
    parser.add_argument('--cn_layers', type=int, default=3, help='number of layers for classification head')
    parser.add_argument('--cn_heads', type=int, default=16, help='number of Transformer heads')
    parser.add_argument('--cd_ff', type=int, default=512, help='Transformer MLP dimension')
    parser.add_argument('--threshold', type=float, default=0.3, help='Classification threshold')

    # Optimization args
    parser.add_argument('--gpus', type=str, default='0', help='GPU Device')
    parser.add_argument('--batch_size', type=int, default=128, help='size of batch')
    parser.add_argument('--tst_epochs', type=int, default=5, help='number of epochs for PatchTST')
    parser.add_argument('--var_epochs', type=int, default=10, help='number of epochs for variable embeddings')
    parser.add_argument('--cls_epochs', type=int, default=10, help='number of epochs for classification')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--tst_lr', type=float, default=1e-4, help='PatchTST learning rate')
    parser.add_argument('--w_lambda', type=float, default=1, help='MI loss weight')
    parser.add_argument('--w_beta', type=float, default=1, help='swap loss weight')
    parser.add_argument('--w_gamma', type=float, default=0.05, help='ranking loss weight')
    parser.add_argument('--seed', type=int, default=2025, help='random seed')

    return parser

