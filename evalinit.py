from misc.evaluation import test_classresults_parallel
import argparse
import os

parser = argparse.ArgumentParser(description="Args")

parser.add_argument("--dataset", type=str, required=False , nargs="+",
                    help="Dataset names allowed")

parser.add_argument("--listres", type=bool, required=False, default=False,
                    help="List results")

parser.add_argument("--exp_names", type=str, required=False,  nargs="+", default="PAPER_90_100_pw_croston__2026_01_23",
                    help="Dataset names allowed")

parser.add_argument("--zratio", type=str, required=False, nargs="+",
                    help="Zero percentages allowed")

parser.add_argument("--models", type=str, required=False, nargs="+",
                    help="Specify models. If not, run all")

parser.add_argument("--cond", type=str, required=False, default="cut",
                    help="Specify models. If not, run all")

args = parser.parse_args()
#for i in range(0,10):
for exp_name in args.exp_names:
    path_exp = os.path.join("./our_setup", exp_name)
    args.rootf=path_exp
    print(args)
#    args.rootf=f"./our_setup/dual_mlp_multi_grid_3_p2_{i}_4533__2026_01_20"
    test_classresults_parallel(args)
    #test_classresults_parallel(args)