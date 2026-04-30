import operator
import math
import random
import re
import json
import sys
import os
from functools import partial
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import pandas as pd

from deap import base, creator, tools, gp


def sanitize_column_name(col_name):
    # Replace hyphens, dots, and other special chars with underscores
    sanitized = col_name.replace('-', '_').replace('.', '_').replace('<', 'lt').replace('>', 'gt').replace('=', 'eq')
    # Remove any remaining invalid characters
    sanitized = re.sub(r'[^a-zA-Z0-9_]', '_', sanitized)
    return sanitized


def load_dataset_config(dataset_name):
    dict_file = f"Data/{dataset_name}/{dataset_name}_dict.csv"

    if not os.path.exists(dict_file):
        raise FileNotFoundError(f"Dictionary file not found: {dict_file}")

    dict_df = pd.read_csv(dict_file)

    target_rows = dict_df[dict_df['target'] == 'T']
    if len(target_rows) == 0:
        raise ValueError(f"No target column found in {dict_file}")

    target_name = target_rows.iloc[0]['name']

    feature_rows = dict_df[dict_df['target'] == 'F']
    feature_names = feature_rows['name'].tolist()
    feature_descriptions = []
    for _, row in feature_rows.head(5).iterrows(): 
        desc = row['f_nl'] if pd.notna(row['f_nl']) else row['name']
        feature_descriptions.append(desc)

    domain_description = (
        f"Predicting {target_name} from features including: " +
        ", ".join(feature_descriptions[:3]) + ", and others."
    )

    task_type = "classification"
    target_name = sanitize_column_name(target_name)
    feature_names = [sanitize_column_name(name) for name in feature_names]
    base_target = target_name.rsplit('_', 1)[0] if '_' in target_name else target_name
    feature_names = [f for f in feature_names if not f.startswith(base_target + '_')]

    return {
        'feature_names': feature_names,
        'target_name': target_name,
        'domain_description': domain_description,
        'task_type': task_type
    }


def get_feature_columns(data, target_col):
    base_target = target_col.rsplit('_', 1)[0] if '_' in target_col else target_col

    feature_cols = []
    for col in data.columns:
        if col == target_col:
            continue
        if col.startswith(base_target + '_'):
            continue
        feature_cols.append(col)

    return feature_cols

TASK_TYPE = "classification"
FEATURE_NAMES = []
TARGET_NAME = ""
DOMAIN_DESCRIPTION = ""
DATASET_NAME = ""
USE_OOD = False

USE_LLM = False 
LLM_TOURNAMENT_SIZE = 10
POP_SIZE = 30
N_GENERATIONS = 10
CXPB, MUTPB = 0.5, 0.2
RANDOM_SEED = 42

def call_llm(prompt: str) -> str:
    import requests
    import os

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY environment variable not set!\n"
            "Set it with: export OPENROUTER_API_KEY='your-api-key'\n"
            "Or run with USE_LLM = False"
        )

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "anthropic/claude-3.5-haiku",  
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024, 
        "temperature": 0.3
    }

    response = requests.post(url, json=payload, headers=headers)
    response.raise_for_status()

    result = response.json()
    return result["choices"][0]["message"]["content"]


def build_tournament_prompt(expressions, fitnesses, feature_names,
                           target_name, domain_description):
    metric = "MSE (lower is better)" if TASK_TYPE == "regression" \
             else "ROC AUC (higher is better)"

    feature_list = ", ".join(feature_names)

    lines = [
        f"Task: {TASK_TYPE}. Predict `{target_name}` from features: {feature_list}.",
        f"Domain: {domain_description}",
        "",
        f"Tournament candidates (evaluated with {metric}):",
    ]

    for i, (expr, score) in enumerate(zip(expressions, fitnesses)):
        lines.append(f"  [{i}] score={score:.4g} expr: {expr}")

    lines.extend([
        "",
        "Pick the BEST candidate considering fitness AND interpretability.",
        'Respond with JSON: {"choice": <index>}'
    ])

    return "\n".join(lines)


def parse_llm_choice(text, n_candidates, fallback_idx):
    try:
        m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            choice = int(obj.get("choice", fallback_idx))
            if 0 <= choice < n_candidates:
                return choice
    except:
        pass

    # Fallback to best fitness
    return fallback_idx

def protected_div(a, b):
    return a / b if abs(b) > 1e-6 else 1.0


def protected_log(a):
    return math.log(abs(a)) if abs(a) > 1e-6 else 0.0


def make_pset(feature_names):
    n_features = len(feature_names) if isinstance(feature_names, list) else feature_names

    pset = gp.PrimitiveSet("MAIN", arity=n_features)

    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    pset.addPrimitive(protected_div, 2)
    pset.addPrimitive(math.sin, 1)
    pset.addPrimitive(math.cos, 1)
    pset.addPrimitive(protected_log, 1)

    pset.addEphemeralConstant("rand", partial(random.uniform, -1, 1))
    if isinstance(feature_names, list):
        rename_map = {f"ARG{i}": name for i, name in enumerate(feature_names)}
        pset.renameArguments(**rename_map)

    return pset

def sel_llm_tournament(individuals, k, tournsize,
                       feature_names, target_name,
                       domain_description):
    chosen = []
    llm_agrees = 0

    # Progress bar setup
    bar_length = 30

    for i in range(k):
        # Show progress bar
        progress = (i + 1) / k
        filled = int(bar_length * progress)
        bar = '█' * filled + '░' * (bar_length - filled)
        percent = progress * 100
        print(f"\r  Selecting via LLM [{bar}] {i+1}/{k} ({percent:.0f}%)", end="", flush=True)

        aspirants = [random.choice(individuals) for _ in range(tournsize)]
        expressions = [str(ind) for ind in aspirants]
        fitnesses = [ind.fitness.values[0] for ind in aspirants]

        fallback_idx = (
            int(np.argmin(fitnesses))
            if TASK_TYPE == "regression"
            else int(np.argmax(fitnesses))
        )

        prompt = build_tournament_prompt(
            expressions, fitnesses, feature_names, target_name, domain_description
        )

        try:
            response = call_llm(prompt)
            choice_idx = parse_llm_choice(response, len(aspirants), fallback_idx)

            if choice_idx == fallback_idx:
                llm_agrees += 1

            chosen.append(aspirants[choice_idx])

        except Exception as e:
            print(f"\n  LLM call {i+1} failed: {e}")
            chosen.append(aspirants[fallback_idx])
    print(f" ✓ Agreement: {llm_agrees}/{k} ({100*llm_agrees/k:.0f}%)")

    return chosen


def load_data(dataset_name, use_ood=False):
    if use_ood:
        train_file = f"Data/{dataset_name}/{dataset_name}_train_ood_best.csv"
        test_file = f"Data/{dataset_name}/{dataset_name}_test_ood_best.csv"

        if not os.path.exists(train_file):
            print(f"Warning: OOD splits not found, falling back to regular train/test")
            train_file = f"Data/{dataset_name}/{dataset_name}_train.csv"
            test_file = f"Data/{dataset_name}/{dataset_name}_test.csv"

        train_data = pd.read_csv(train_file)
        test_data = pd.read_csv(test_file)

        train_data.columns = [sanitize_column_name(col) for col in train_data.columns]
        test_data.columns = [sanitize_column_name(col) for col in test_data.columns]
        feature_cols = get_feature_columns(train_data, TARGET_NAME)

        X_train = train_data[feature_cols].values
        y_train = train_data[TARGET_NAME].values
        X_test = test_data[feature_cols].values
        y_test = test_data[TARGET_NAME].values

        mean = np.mean(X_train, axis=0)
        std = np.std(X_train, axis=0)
        std[std == 0] = 1.0

        X_train = (X_train - mean) / std
        X_test = (X_test - mean) / std

    else:
        prep_file = f"Data/{dataset_name}/{dataset_name}_prep.csv"
        data = pd.read_csv(prep_file)
        data.columns = [sanitize_column_name(col) for col in data.columns]
        feature_cols = get_feature_columns(data, TARGET_NAME)

        X = data[feature_cols].values
        y = data[TARGET_NAME].values
        std = np.std(X, axis=0)
        std[std == 0] = 1.0
        X = (X - np.mean(X, axis=0)) / std
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
        )

    return X_train, X_test, y_train, y_test

def make_eval_fn(pset, X, y):

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def evaluate(individual):

        try:
            func = gp.compile(individual, pset)
            raw = np.array([func(*row) for row in X], dtype=float)

            if not np.all(np.isfinite(raw)):
                return (0.5,) if TASK_TYPE == "classification" else (float("inf"),)

            # ---------------- regression ----------------
            if TASK_TYPE == "regression":
                mse = np.mean((raw - y) ** 2)
                return (mse,)

            # ---------------- classification ----------------
            probs = sigmoid(raw)

            if np.std(probs) < 1e-12:
                return (0.5,)

            try:
                auc = roc_auc_score(y, probs)
            except:
                return (0.5,)

            if not np.isfinite(auc):
                return (0.5,)

            return (auc,)

        except:
            return (0.5,) if TASK_TYPE == "classification" else (float("inf"),)

    return evaluate

def main():
    global TASK_TYPE, FEATURE_NAMES, TARGET_NAME, DOMAIN_DESCRIPTION, DATASET_NAME, USE_OOD, USE_LLM

    if len(sys.argv) < 2:
        print("Usage: python3 LLM-GP.py <dataset_name> [--use-llm] [--ood]")
        print("\nExamples:")
        print("  python3 LLM-GP.py adult")
        print("  python3 LLM-GP.py adult --use-llm")
        print("  python3 LLM-GP.py adult --ood")
        print("  python3 LLM-GP.py adult --use-llm --ood")
        sys.exit(1)

    DATASET_NAME = sys.argv[1]
    USE_LLM = '--use-llm' in sys.argv
    USE_OOD = '--ood' in sys.argv

    print("=" * 80)
    print(f"Loading dataset: {DATASET_NAME}")
    config = load_dataset_config(DATASET_NAME)
    FEATURE_NAMES = config['feature_names']
    TARGET_NAME = config['target_name']
    DOMAIN_DESCRIPTION = config['domain_description']
    TASK_TYPE = config['task_type']

    print(f"Target: {TARGET_NAME}")
    print(f"Features: {len(FEATURE_NAMES)} features")
    print(f"Domain: {DOMAIN_DESCRIPTION}")
    print(f"LLM Guidance: {'ENABLED' if USE_LLM else 'DISABLED'}")
    print(f"Split Type: {'Out-of-Distribution' if USE_OOD else 'In-Distribution'}")
    print("=" * 80)
    print()

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    X_train, X_test, y_train, y_test = load_data(DATASET_NAME, USE_OOD)
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print()

    pset = make_pset(FEATURE_NAMES)

    if TASK_TYPE == "regression":
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        creator.create("Individual", gp.PrimitiveTree,
                       fitness=creator.FitnessMin)
    else:
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        creator.create("Individual", gp.PrimitiveTree,
                       fitness=creator.FitnessMax)

    toolbox = base.Toolbox()

    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    toolbox.register("individual", tools.initIterate,
                     creator.Individual, toolbox.expr)
    toolbox.register("population", tools.initRepeat,
                     list, toolbox.individual)

    toolbox.register("compile", gp.compile, pset=pset)
    toolbox.register("evaluate", make_eval_fn(pset, X_train, y_train))

    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

    # Decorate mutate to return a tuple
    toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))
    toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))

    if USE_LLM:
        print("=" * 60)
        print(f"Using LLM-guided tournament selection")
        print(f"Tournament size: {LLM_TOURNAMENT_SIZE}")
        print("=" * 60)
        toolbox.register(
            "select",
            sel_llm_tournament,
            tournsize=LLM_TOURNAMENT_SIZE,
            feature_names=FEATURE_NAMES,
            target_name=TARGET_NAME,
            domain_description=DOMAIN_DESCRIPTION,
        )
    else:
        print("=" * 60)
        print("Using standard tournament selection")
        print("=" * 60)
        toolbox.register("select", tools.selTournament,
                         tournsize=LLM_TOURNAMENT_SIZE)

    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(5)

    stats = tools.Statistics(lambda ind: ind.fitness.values)

    stats.register("avg", lambda x: np.mean([v[0] for v in x]))

    if TASK_TYPE == "classification":
        stats.register("best", lambda x: np.max([v[0] for v in x]))
    else:
        stats.register("best", lambda x: np.min([v[0] for v in x]))

    logbook = tools.Logbook()
    logbook.header = ['gen', 'nevals'] + (stats.fields if stats else [])

    early_stop_patience = 2  
    early_stop_threshold = 0.01
    best_fitness = None
    generations_without_improvement = 0

    auc_progression = []
    invalid_ind = [ind for ind in pop if not ind.fitness.valid]
    fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
    for ind, fit in zip(invalid_ind, fitnesses):
        ind.fitness.values = fit

    if hof is not None:
        hof.update(pop)

    record = stats.compile(pop) if stats else {}
    logbook.record(gen=0, nevals=len(invalid_ind), **record)
    print(logbook.stream)

    if TASK_TYPE == "classification":
        best_fitness = max([ind.fitness.values[0] for ind in pop])
    else:
        best_fitness = min([ind.fitness.values[0] for ind in pop])

    if TASK_TYPE == "classification" and hof:
        try:
            func = toolbox.compile(hof[0])
            raw = np.array([func(*row) for row in X_test], dtype=float)
            if np.all(np.isfinite(raw)):
                probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -20, 20)))
                if np.std(probs) > 1e-12:
                    test_auc = roc_auc_score(y_test, probs)
                    auc_progression.append({
                        'generation': 0,
                        'train_auc': best_fitness,
                        'test_auc': test_auc
                    })
        except:
            pass

    for gen in range(1, N_GENERATIONS + 1):
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))

        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CXPB:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values

        for mutant in offspring:
            if random.random() < MUTPB:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit

        pop[:] = offspring
        if hof is not None:
            hof.update(pop)

        record = stats.compile(pop) if stats else {}
        logbook.record(gen=gen, nevals=len(invalid_ind), **record)
        print(logbook.stream)

        if TASK_TYPE == "classification":
            current_best = max([ind.fitness.values[0] for ind in pop])
            improvement = current_best - best_fitness
        else:
            current_best = min([ind.fitness.values[0] for ind in pop])
            improvement = best_fitness - current_best

        if improvement > early_stop_threshold:
            best_fitness = current_best
            generations_without_improvement = 0
        else:
            generations_without_improvement += 1

        if TASK_TYPE == "classification" and hof:
            try:
                func = toolbox.compile(hof[0])
                raw = np.array([func(*row) for row in X_test], dtype=float)
                if np.all(np.isfinite(raw)):
                    probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -20, 20)))
                    if np.std(probs) > 1e-12:
                        test_auc = roc_auc_score(y_test, probs)
                        auc_progression.append({
                            'generation': gen,
                            'train_auc': current_best,
                            'test_auc': test_auc
                        })
            except:
                pass

        if generations_without_improvement >= early_stop_patience:
            print(f"\nEarly stopping at generation {gen}: no improvement > {early_stop_threshold:.2%} for {early_stop_patience} generations")
            break

    if auc_progression:
        progression_df = pd.DataFrame(auc_progression)
        split_type = "ood" if USE_OOD else "iid"
        llm_type = "llm" if USE_LLM else "standard"
        progression_file = f"auc_progression_{DATASET_NAME}_{llm_type}_{split_type}.csv"
        progression_df.to_csv(progression_file, index=False)
        print(f"\nAUC progression saved to: {progression_file}")

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print("\nHall of Fame (Training Performance):")
    for i, ind in enumerate(hof, 1):
        print(f"  {i}. {ind.fitness.values[0]:.4f}: {ind}")

    print("\n" + "=" * 80)
    print("TEST SET PERFORMANCE")
    print("=" * 80)
    for i, ind in enumerate(hof, 1):
        try:
            func = toolbox.compile(ind)
            raw = np.array([func(*row) for row in X_test], dtype=float)

            if TASK_TYPE == "regression":
                mse = np.mean((raw - y_test) ** 2)
                print(f"  {i}. Test MSE: {mse:.4f}")
            else:
                probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -20, 20)))
                if np.std(probs) > 1e-12:
                    auc = roc_auc_score(y_test, probs)
                    print(f"  {i}. Test AUC: {auc:.4f} | {ind}")
                else:
                    print(f"  {i}. Test AUC: N/A (constant predictions) | {ind}")
        except Exception as e:
            print(f"  {i}. Test evaluation failed: {e}")

    return pop, hof


if __name__ == "__main__":
    main()