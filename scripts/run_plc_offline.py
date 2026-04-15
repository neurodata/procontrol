import os
import numpy as np
from tqdm import tqdm
from joblib import Parallel, delayed, dump

from src import PLCLearner, ForagingEnv, evaluate
import argparse


def form_buffer(data, gamma=0.99):
    buffer = {"s": [], "a": [], "t": [], "r": [], "s_next": [], "g": []}

    # add the last interaction
    s, a, t, r, s_next = data[-1]
    buffer["s"].append(s)
    buffer["a"].append(a)
    buffer["r"].append(r)
    buffer["t"].append(t)
    buffer["s_next"].append(s_next)
    buffer["g"].append(0)

    # add the other interactions
    g_t = 0
    for i in range(len(data) - 2, -1, -1):
        s, a, t, r, s_next = data[i]
        r_next = data[i + 1][3]
        g_t = r_next + gamma * g_t

        buffer["s"].append(s)
        buffer["a"].append(a)
        buffer["r"].append(r)
        buffer["t"].append(t)
        buffer["s_next"].append(s_next)
        buffer["g"].append(g_t)

    return buffer


def run_replicate(
    regressor="nn",
    warmup_period=200,
    horizon=5,
    eval_period=100,
    terminal_time=2000,
    stochastic=False,
    state_dim=7,
    action_dim=3,
    gamma=0.9,
    verbose=False,
    **kwargs,
):
    env = ForagingEnv(stochastic=stochastic)

    # ---- Phase 1: Collect all data offline using random actions ----
    data = []
    for t in range(terminal_time):
        state = env.get_state()
        action = np.random.choice(action_dim)
        next_state, reward = env.step(action)
        data.append((state, action, t, reward, next_state))

    # ---- Phase 2: For each time T, fit learner on data[:T] and evaluate ----
    learner = PLCLearner(
        state_dim=state_dim,
        action_dim=action_dim,
        horizon=horizon,
        gamma=gamma,
        regressor=regressor,
    )

    t_list = []
    pregret_list = []

    for t in tqdm(range(warmup_period, terminal_time)):
        if t % eval_period != 0:
            continue

        # Fit on all data up to time t
        buffer = form_buffer(data[:t], gamma=gamma)
        learner.update(buffer)

        # Evaluate
        state = data[t][0]  # state at time t
        pregret = evaluate(learner, env, state, t)
        pregret_list.append(pregret)
        t_list.append(t)

        if verbose:
            print(f"[t = {t}] pregret = {pregret:.3f}")

    return pregret_list, t_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stochastic", action="store_true", help="Enable stochastic environment"
    )
    parser.add_argument(
        "--regressor",
        type=str,
        default="nn",
        choices=["nn", "rf"],
        help="Type of regressor",
    )
    parser.add_argument(
        "--eval_period", type=int, default=100, help="Evaluation interval"
    )
    parser.add_argument("--warmup_period", type=int, default=200, help="Warmup period")
    parser.add_argument("--terminal_time", type=int, default=2000, help="Terminal time")
    parser.add_argument("--horizon", type=int, default=5, help="Horizon")
    parser.add_argument("--gamma", type=float, default=0.9, help="Discount factor")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--num_reps", type=int, default=10, help="Number of replicates")

    args = parser.parse_args()
    args_dict = vars(args)

    os.makedirs("data", exist_ok=True)

    output = Parallel(n_jobs=args.num_reps)(
        delayed(run_replicate)(**args_dict) for _ in range(args.num_reps)
    )

    pregrets = [p for p, _ in output]
    times = output[0][1]

    results = {"pregrets": pregrets, "times": times, "metadata": args_dict}

    dump(results, f"data/results_plc_offline_{args.regressor}.joblib")
    print(f"Successfully saved results to data/results_plc_offline_{args.regressor}.joblib")


if __name__ == "__main__":
    main()
