
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import operator
import math
import random
import re
from functools import partial
from deap import base, creator, tools, gp
import warnings
warnings.filterwarnings('ignore')

def sanitize_column_name(col_name):
    """Convert column name to valid Python identifier."""
    sanitized = col_name.replace('-', '_').replace('.', '_').replace('<', 'lt').replace('>', 'gt').replace('=', 'eq')
    sanitized = re.sub(r'[^a-zA-Z0-9_]', '_', sanitized)
    return sanitized


def get_feature_columns(data, target_col):
    """Get feature columns, excluding target and its one-hot encoded variants."""
    base_target = target_col.rsplit('_', 1)[0] if '_' in target_col else target_col

    feature_cols = []
    for col in data.columns:
        if col == target_col:
            continue
        # Exclude all columns that start with base_target + '_'
        if col.startswith(base_target + '_'):
            continue
        feature_cols.append(col)

    return feature_cols

DATASETS = [
    # Classification datasets
    # ("adult", "income_<=50K", "classification"),
    # ("breast_cancer_diagnostic", "Diagnosis_B", "classification"),
    # ("cervical_cancer", "Biopsy", "classification"),
    # ("chronic_kidney_disease", "class_ckd", "classification"),
    # ("hepatitis", "Class_2", "classification"),
    # ("mammographic_mass", "Severity_0", "classification"),
    # ("bank_marketing", "y_yes", "classification"),
    # ("openml_diabetes", "class_tested_negative", "classification"),
    # ("german_credit", "class", "classification"),
    ("hnc","target", "classification"),
    # Regression datasets
    # ("bike_sharing", "cnt", "regression"),
    # ("airfoil_noise", "scaled-sound-pressure", "regression"),
    # ("communities_crime", "ViolentCrimesPerPop", "regression"),
]

POP_SIZE = 30
N_GENERATIONS = 15
CXPB, MUTPB = 0.5, 0.2
TOURNAMENT_SIZE = 3
RANDOM_SEED = 42

TRAIN_SIZE = 0.6  
TEST_SIZE = 0.2   
N_SPLIT_CANDIDATES = 20  


def protected_div(a, b):
    return a / b if abs(b) > 1e-6 else 1.0

def protected_log(a):
    return math.log(abs(a)) if abs(a) > 1e-6 else 0.0

def make_pset(n_features):
    pset = gp.PrimitiveSet("MAIN", arity=n_features)
    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    pset.addPrimitive(protected_div, 2)
    pset.addPrimitive(math.sin, 1)
    pset.addPrimitive(math.cos, 1)
    pset.addPrimitive(protected_log, 1)
    pset.addEphemeralConstant("rand", partial(random.uniform, -1, 1))
    return pset

def create_ood_split_by_feature(X, y, feature_idx, percentile_low, percentile_high):
    """
    Create OOD split by selecting train from one end of feature distribution.

    Train: samples where feature is in [percentile_low, percentile_high]
    Test: samples where feature is outside this range
    """
    feature_vals = X[:, feature_idx]
    low_thresh = np.percentile(feature_vals, percentile_low)
    high_thresh = np.percentile(feature_vals, percentile_high)

    train_mask = (feature_vals >= low_thresh) & (feature_vals <= high_thresh)
    test_mask = ~train_mask

    X_train_all = X[train_mask]
    y_train_all = y[train_mask]
    X_test_all = X[test_mask]
    y_test_all = y[test_mask]

    if len(X_train_all) < 10 or len(X_test_all) < 10:
        return None

    try:
        X_train, _, y_train, _ = train_test_split(
            X_train_all, y_train_all, train_size=0.75, random_state=RANDOM_SEED, stratify=y_train_all
        )
        X_test, _, y_test, _ = train_test_split(
            X_test_all, y_test_all, train_size=0.5, random_state=RANDOM_SEED, stratify=y_test_all
        )
    except:
        return None

    return X_train, X_test, y_train, y_test


def generate_split_strategies(n_features):
    """Generate different OOD split strategies."""
    strategies = []

    # Strategy 1: Train on low values, test on high values
    for feat_idx in range(min(n_features, 5)):  # Try first 5 features
        strategies.append({
            'name': f'low_train_feat{feat_idx}',
            'feature': feat_idx,
            'percentile_low': 0,
            'percentile_high': 60
        })

    # Strategy 2: Train on high values, test on low values
    for feat_idx in range(min(n_features, 5)):
        strategies.append({
            'name': f'high_train_feat{feat_idx}',
            'feature': feat_idx,
            'percentile_low': 40,
            'percentile_high': 100
        })

    # Strategy 3: Train on middle, test on extremes
    for feat_idx in range(min(n_features, 5)):
        strategies.append({
            'name': f'middle_train_feat{feat_idx}',
            'feature': feat_idx,
            'percentile_low': 30,
            'percentile_high': 70
        })

    # Strategy 4: Train on extremes, test on middle
    for feat_idx in range(min(n_features, 5)):
        strategies.append({
            'name': f'extreme_train_feat{feat_idx}',
            'feature': feat_idx,
            'percentile_low': 0,
            'percentile_high': 30
        })

    return strategies[:N_SPLIT_CANDIDATES]


def train_simple_gp(X_train, y_train, n_features, X_test=None, y_test=None, dataset_name=None, split_name=None, task_type="classification"):
    """Train a simple GP model quickly and optionally track progression."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    pset = make_pset(n_features)

    if 'FitnessMax' in dir(creator):
        del creator.FitnessMax
    if 'FitnessMin' in dir(creator):
        del creator.FitnessMin
    if 'Individual' in dir(creator):
        del creator.Individual

    # Create fitness based on task type
    if task_type == "regression":
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)
    else:
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

    progression = [] if X_test is not None and y_test is not None else None

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def evaluate(individual):
        try:
            func = gp.compile(individual, pset)
            raw = np.array([func(*row) for row in X_train], dtype=float)
            if not np.all(np.isfinite(raw)):
                return (0.5,) if task_type == "classification" else (1e10,)

            if task_type == "regression":
                # MSE for regression
                mse = np.mean((raw - y_train) ** 2)
                return (mse if np.isfinite(mse) else 1e10,)
            else:
                # AUC for classification
                probs = sigmoid(raw)
                if np.std(probs) < 1e-12:
                    return (0.5,)
                auc = roc_auc_score(y_train, probs)
                return (auc if np.isfinite(auc) else 0.5,)
        except:
            return (0.5,) if task_type == "classification" else (1e10,)

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluate)
    toolbox.register("select", tools.selTournament, tournsize=TOURNAMENT_SIZE)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
    toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))
    toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))

    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(1)

    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    hof.update(pop)

    if progression is not None:
        train_score = hof[0].fitness.values[0]
        test_score = evaluate_on_test(hof[0], pset, X_test, y_test, task_type)
        progression.append({
            'generation': 0,
            'train_auc': train_score,
            'test_auc': test_score
        })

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
        for ind in invalid_ind:
            ind.fitness.values = toolbox.evaluate(ind)

        pop[:] = offspring
        hof.update(pop)

        if progression is not None:
            train_score = hof[0].fitness.values[0]
            test_score = evaluate_on_test(hof[0], pset, X_test, y_test, task_type)
            progression.append({
                'generation': gen,
                'train_auc': train_score,
                'test_auc': test_score
            })

    if progression is not None and dataset_name is not None and split_name is not None:
        progression_df = pd.DataFrame(progression)
        progression_file = f"auc_progression_{dataset_name}_{split_name}.csv"
        progression_df.to_csv(progression_file, index=False)

    return hof[0], pset


def evaluate_on_test(individual, pset, X_test, y_test, task_type="classification"):
    """Evaluate individual on test set."""
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    try:
        func = gp.compile(individual, pset)
        raw = np.array([func(*row) for row in X_test], dtype=float)
        if not np.all(np.isfinite(raw)):
            return 0.5 if task_type == "classification" else 1e10

        if task_type == "regression":
            mse = np.mean((raw - y_test) ** 2)
            return mse if np.isfinite(mse) else 1e10
        else:
            probs = sigmoid(raw)
            if np.std(probs) < 1e-12:
                return 0.5
            auc = roc_auc_score(y_test, probs)
            return auc if np.isfinite(auc) else 0.5
    except:
        return 0.5 if task_type == "classification" else 1e10

def main():
    print("=" * 80)
    print("SYSTEMATIC OOD SPLIT CREATION - FINDING MAXIMUM PERFORMANCE GAPS")
    print("=" * 80)
    print(f"Strategy: Try {N_SPLIT_CANDIDATES} different feature-based splits")
    print(f"Goal: Find splits with largest performance degradation")
    print("=" * 80)
    print()

    all_results = []

    for dataset_name, target_col, task_type in DATASETS:
        print(f"\n{'='*80}")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*80}")

        try:
            prep_file = f"Data/{dataset_name}/{dataset_name}_prep.csv"
            data = pd.read_csv(prep_file)
            data.columns = [sanitize_column_name(col) for col in data.columns]
            target_col_sanitized = sanitize_column_name(target_col)
            feature_cols = get_feature_columns(data, target_col_sanitized)

            X = data[feature_cols].values
            y = data[target_col_sanitized].values
            n_features = X.shape[1]
            std = np.std(X, axis=0)
            std[std == 0] = 1.0
            X = (X - np.mean(X, axis=0)) / std

            print(f"  Data shape: {X.shape}")
            print(f"  Generating {N_SPLIT_CANDIDATES} split candidates...")
            strategies = generate_split_strategies(n_features)
            results = []
            for i, strategy in enumerate(strategies):
                print(f"    Evaluating split {i+1}/{len(strategies)}: {strategy['name']}", end="... ")

                split_data = create_ood_split_by_feature(
                    X, y,
                    strategy['feature'],
                    strategy['percentile_low'],
                    strategy['percentile_high']
                )

                if split_data is None:
                    print("FAILED (insufficient data)")
                    continue

                X_train, X_test, y_train, y_test = split_data
                best_ind, pset = train_simple_gp(X_train, y_train, n_features, task_type=task_type)
                train_auc = evaluate_on_test(best_ind, pset, X_train, y_train, task_type)
                test_auc = evaluate_on_test(best_ind, pset, X_test, y_test, task_type)

                if task_type == "regression":
                    gap = test_auc - train_auc 
                else:
                    gap = train_auc - test_auc  

                print(f"Train: {train_auc:.3f}, Test: {test_auc:.3f}, Gap: {gap:.3f}")

                results.append({
                    'strategy': strategy['name'],
                    'feature': strategy['feature'],
                    'train_auc': train_auc,
                    'test_auc': test_auc,
                    'gap': gap,
                    'train_size': len(X_train),
                    'test_size': len(X_test)
                })

            results.sort(key=lambda x: x['gap'], reverse=True)
            if results:
                worst_split = results[0]
                print(f"\n  WORST SPLIT (Largest Performance Gap):")
                print(f"    Strategy: {worst_split['strategy']}")
                print(f"    Feature: {worst_split['feature']}")
                print(f"    Train AUC: {worst_split['train_auc']:.4f}")
                print(f"    Test AUC: {worst_split['test_auc']:.4f}")
                print(f"    Performance Gap: {worst_split['gap']:.4f}")
                print(f"    Train size: {worst_split['train_size']}, Test size: {worst_split['test_size']}")

                # Recreate worst split and save
                worst_strategy = strategies[[s['name'] for s in strategies].index(worst_split['strategy'])]
                X_train, X_test, y_train, y_test = create_ood_split_by_feature(
                    X, y,
                    worst_strategy['feature'],
                    worst_strategy['percentile_low'],
                    worst_strategy['percentile_high']
                )

                print(f"\n  Training on worst OOD split to track progression...")
                _ = train_simple_gp(
                    X_train, y_train, n_features,
                    X_test=X_test, y_test=y_test,
                    dataset_name=dataset_name, split_name="standard_ood",
                    task_type=task_type
                )

                train_df = pd.DataFrame(X_train, columns=feature_cols)
                train_df[target_col_sanitized] = y_train
                test_df = pd.DataFrame(X_test, columns=feature_cols)
                test_df[target_col_sanitized] = y_test

                train_file = f"Data/{dataset_name}/{dataset_name}_train_ood_best.csv"
                test_file = f"Data/{dataset_name}/{dataset_name}_test_ood_best.csv"
                train_df.to_csv(train_file, index=False)
                test_df.to_csv(test_file, index=False)

                print(f"    Saved OOD splits to: {train_file}, {test_file}")
                print(f"\n  Evaluating IN-DISTRIBUTION (IID) performance...")
                if task_type == "classification":
                    X_train_iid, X_test_iid, y_train_iid, y_test_iid = train_test_split(
                        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
                    )
                else:
                    X_train_iid, X_test_iid, y_train_iid, y_test_iid = train_test_split(
                        X, y, test_size=0.2, random_state=RANDOM_SEED
                    )

                best_ind_iid, pset_iid = train_simple_gp(
                    X_train_iid, y_train_iid, n_features,
                    X_test=X_test_iid, y_test=y_test_iid,
                    dataset_name=dataset_name, split_name="standard_iid",
                    task_type=task_type
                )
                test_auc_iid = evaluate_on_test(best_ind_iid, pset_iid, X_test_iid, y_test_iid, task_type)

                print(f"    IID Test AUC: {test_auc_iid:.4f}")
                print(f"    OOD Test AUC: {worst_split['test_auc']:.4f}")
                print(f"    Performance Drop: {test_auc_iid - worst_split['test_auc']:.4f}")

                all_results.append({
                    'dataset': dataset_name,
                    'P_IID': test_auc_iid,
                    'P_OOD': worst_split['test_auc'],
                    'F_CUT': feature_cols[worst_split['feature']]
                })

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 80)
    print("SAVING RESULTS SUMMARY")
    print("=" * 80)

    if all_results:
        results_df = pd.DataFrame(all_results)
        output_file = "ood_performance_summary_contd.csv"
        results_df.to_csv(output_file, index=False)
        print(f"\nResults saved to: {output_file}")
        print("\nSummary:")
        print(results_df.to_string(index=False))
    else:
        print("No results to save.")


if __name__ == "__main__":
    main()
