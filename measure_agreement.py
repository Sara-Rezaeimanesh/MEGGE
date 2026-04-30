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
    sanitized = col_name.replace('-', '_').replace('.', '_').replace('<', 'lt').replace('>', 'gt').replace('=', 'eq')
    sanitized = re.sub(r'[^a-zA-Z0-9_]', '_', sanitized)
    return sanitized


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


def call_llm(prompt: str) -> str:
    import requests
    api_key = os.getenv("OPENROUTER_API_KEY", "")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not set")

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "anthropic/claude-3.5-haiku",
        "messages": [{"role": "user", "content": prompt}]
    }

    try:
        response = requests.post(url, json=payload, headers=headers, timeout=30)
        response.raise_for_status()
        result = response.json()
        return result['choices'][0]['message']['content']
    except Exception as e:
        print(f"LLM call failed: {e}")
        return None


def build_llm_prompt(expressions, fitnesses, feature_names, target_name, domain_description):
    metric = "ROC AUC (higher is better)"
    feature_list = ", ".join(feature_names)

    lines = [
        f"Task: classification. Predict `{target_name}` from features: {feature_list}.",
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


def sel_llm_tournament_with_comparison(individuals, k, tournsize, feature_names, target_name, domain_description, toolbox):
    chosen = []
    agreements = 0
    total_tournaments = k

    for _ in range(k):
        aspirants_idx = [random.randint(0, len(individuals) - 1) for _ in range(tournsize)]
        aspirants = [individuals[i] for i in aspirants_idx]

        fitnesses = [ind.fitness.values[0] for ind in aspirants]
        expressions = [str(ind) for ind in aspirants]

        prompt = build_llm_prompt(expressions, fitnesses, feature_names, target_name, domain_description)
        llm_response = call_llm(prompt)

        if llm_response:
            best_idx = max(range(len(fitnesses)), key=lambda i: fitnesses[i])
            llm_choice_idx = parse_llm_choice(llm_response, len(aspirants), best_idx)
        else:
            llm_choice_idx = max(range(len(fitnesses)), key=lambda i: fitnesses[i])

        standard_choice_idx = max(range(len(fitnesses)), key=lambda i: fitnesses[i])

        if llm_choice_idx == standard_choice_idx:
            agreements += 1
        chosen.append(aspirants[llm_choice_idx])

    return chosen, agreements, total_tournaments


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 measure_agreement.py <dataset>")
        sys.exit(1)

    DATASET_NAME = sys.argv[1]
    USE_OOD = '--ood' in sys.argv

    RANDOM_SEED = 42
    POP_SIZE = 30
    N_GENERATIONS = 10
    CXPB, MUTPB = 0.5, 0.2
    LLM_TOURNAMENT_SIZE = 10

    print("=" * 80)
    print("MEASURING AGREEMENT: LLM-GP vs Standard Tournament Selection")
    print("=" * 80)
    print(f"Dataset: {DATASET_NAME}")
    print(f"Split: {'OOD' if USE_OOD else 'IID'}")
    print(f"Tournament size: {LLM_TOURNAMENT_SIZE}")
    print("=" * 80)
    print()

    config = load_dataset_config(DATASET_NAME)
    FEATURE_NAMES = config['feature_names']
    TARGET_NAME = config['target_name']
    DOMAIN_DESCRIPTION = config['domain_description']

    prep_file = f"Data/{DATASET_NAME}/{DATASET_NAME}_prep.csv"
    data = pd.read_csv(prep_file)
    data.columns = [sanitize_column_name(col) for col in data.columns]
    feature_cols = get_feature_columns(data, TARGET_NAME)

    X = data[feature_cols].values
    y = data[TARGET_NAME].values

    std = np.std(X, axis=0)
    std[std == 0] = 1.0
    X = (X - np.mean(X, axis=0)) / std

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    pset = make_pset(FEATURE_NAMES)

    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def evaluate(individual):
        try:
            func = gp.compile(individual, pset)
            raw = np.array([func(*row) for row in X_train], dtype=float)
            if not np.all(np.isfinite(raw)):
                return (0.5,)
            probs = sigmoid(raw)
            if np.std(probs) < 1e-12:
                return (0.5,)
            auc = roc_auc_score(y_train, probs)
            return (auc if np.isfinite(auc) else 0.5,)
        except:
            return (0.5,)

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)
    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
    toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))
    toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))

    pop = toolbox.population(n=POP_SIZE)
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    agreement_data = []

    print(f"{'Gen':<5} {'Agreements':<12} {'Total':<8} {'Agreement %':<12} {'Avg Fitness'}")
    print("-" * 60)

    for gen in range(N_GENERATIONS):
        offspring, agreements, total = sel_llm_tournament_with_comparison(
            pop, POP_SIZE, LLM_TOURNAMENT_SIZE,
            FEATURE_NAMES, TARGET_NAME, DOMAIN_DESCRIPTION, toolbox
        )

        agreement_pct = (agreements / total) * 100 if total > 0 else 0
        avg_fitness = np.mean([ind.fitness.values[0] for ind in pop])

        print(f"{gen:<5} {agreements:<12} {total:<8} {agreement_pct:<12.1f} {avg_fitness:.4f}")

        agreement_data.append({
            'generation': gen,
            'agreements': agreements,
            'total_tournaments': total,
            'agreement_pct': agreement_pct,
            'avg_fitness': avg_fitness
        })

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

    df = pd.DataFrame(agreement_data)
    output_file = f"agreement_{DATASET_NAME}_{'ood' if USE_OOD else 'iid'}.csv"
    df.to_csv(output_file, index=False)

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    overall_agreements = df['agreements'].sum()
    overall_total = df['total_tournaments'].sum()
    overall_pct = (overall_agreements / overall_total) * 100 if overall_total > 0 else 0

    print(f"Overall Agreement: {overall_agreements}/{overall_total} ({overall_pct:.1f}%)")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
