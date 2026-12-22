"""Editorial roles in the two pipelines, independent of static call relationships.

The four pillars of probly are transformation, representation, quantification and
evaluation. A decision is an optional branch from representation. The shapiq roles
follow the interfaces of explainers, games, computers and interaction values.
"""

from __future__ import annotations

from pathlib import PurePosixPath

PHASES = [
    {
        "id": "p1",
        "lib": "probly",
        "title": "Prepare the model",
        "short": "Transform or calibrate",
        "intro": "Which changes make the predictor suitable for this uncertainty method?",
        "input": "A predictor and a method",
        "output": "A configured predictor",
        "detail": (
            "A transformation adapts the predictor. Some methods also need training or calibration."
        ),
        "tips": "Keep training and calibration data separate from evaluation data.",
        "anchors": [
            "probly.transformation.ensemble._common.ensemble",
            "probly.transformation.dropout._common.dropout",
            "probly.transformation.transformation.predictor_transformation",
            "probly.predictor._common.Predictor",
            "probly.calibrator._common.calibrate",
        ],
    },
    {
        "id": "p2",
        "lib": "probly",
        "title": "Represent predictions",
        "short": "Collect model outputs",
        "intro": "What can the model tell us about each input?",
        "input": "One or more predictions per input",
        "output": "A representation such as a sample or distribution",
        "detail": (
            "A representer organizes model outputs. A sampler can evaluate ensemble members or "
            "collect repeated stochastic predictions."
        ),
        "tips": "Keep the input, class and sample axes distinct.",
        "anchors": [
            "probly.representer._representer.representer",
            "probly.representer.sampler._common.IterableSampler",
            "probly.representer.sampler._common.Sampler",
            "probly.representation.sample._common.Sample",
            "probly.integrations.transformers.extract_predictions",
        ],
    },
    {
        "id": "p3",
        "lib": "probly",
        "title": "Measure uncertainty",
        "short": "Quantify or decompose",
        "intro": "How much uncertainty does the representation contain?",
        "input": "A predictive representation",
        "output": "A score or a decomposition",
        "detail": (
            "The representation determines which measures and decompositions apply. A sample of "
            "categorical predictions supports entropy decomposition."
        ),
        "tips": "Check the unit, logarithm base and weighting assumptions.",
        "anchors": [
            "probly.quantification._quantification.quantify",
            "probly.quantification._quantification.measure",
            "probly.quantification._quantification.decompose",
            "probly.quantification.decomposition.entropy._common.SecondOrderEntropyDecomposition",
            "probly.quantification.decomposition.variance._common.SecondOrderVarianceDecomposition",
        ],
    },
    {
        "id": "p4",
        "lib": "probly",
        "title": "Make a decision",
        "short": "Optional decision rule",
        "intro": "Which action or prediction follows from the model outputs?",
        "input": "A predictive representation",
        "output": "A decision or a predictive distribution",
        "detail": (
            "A decision rule can use the same representation as a quantifier. Neither has to "
            "run before the other."
        ),
        "tips": "Choose the rule that matches the decision problem.",
        "anchors": [
            "probly.decider._decider.Decider",
            "probly.decider.categorical_distribution._common.categorical_from_mean",
            "probly.decider.categorical_distribution._common.categorical_from_maximin",
            "probly.decider.categorical_distribution._common.mean_field_categorical",
        ],
    },
    {
        "id": "p5",
        "lib": "probly",
        "title": "Evaluate uncertainty",
        "short": "Assess downstream utility",
        "intro": "Does a high score identify inputs that need extra scrutiny?",
        "input": "Scores and task-specific labels or reference data",
        "output": "Metrics, curves or learning trajectories",
        "detail": (
            "Evaluation checks how well a score supports tasks such as selective prediction or "
            "detection of unfamiliar inputs."
        ),
        "tips": "Use an appropriate held-out dataset and report the task.",
        "anchors": [
            "probly.evaluation.selective_prediction._common.selective_prediction",
            "probly.evaluation.ood.evaluate_ood",
            "probly.evaluation.active_learning.loop.active_learning_steps",
            "probly.metrics._common.expected_calibration_error",
        ],
    },
    {
        "id": "s1",
        "lib": "shapiq",
        "title": "Choose a target",
        "short": "Specify the explanation",
        "intro": "Which quantity do you want to explain, and at what interaction order?",
        "input": "A model or a game",
        "output": "An output, index and maximum order",
        "detail": (
            "A specialized explainer can select a computation method. A game already defines "
            "the scalar output."
        ),
        "tips": "Keep the target fixed across coalitions.",
        "anchors": [
            "shapiq.explainer.base.Explainer",
            "shapiq.explainer.agnostic.AgnosticExplainer",
            "shapiq.explainer.tabular.TabularExplainer",
            "shapiq.explainer.utils.get_predict_function_and_model_type",
            "shapiq.explainer.validation.validate_index_and_max_order",
        ],
    },
    {
        "id": "s2",
        "lib": "shapiq",
        "title": "Define the game",
        "short": "Score coalitions",
        "intro": "What score does a selected group of players receive?",
        "input": "A Boolean matrix of player selections",
        "output": "One scalar value per coalition",
        "detail": (
            "A game defines what players represent and how absent players affect the score. An "
            "imputer can supply missing values."
        ),
        "tips": "Check the empty coalition and whether scores are centered.",
        "anchors": [
            "shapiq.game.Game",
            "shapiq.game.Game.value_function",
            "shapiq.imputer.base.Imputer",
            "shapiq_games.vision.image_classifier.ImageClassifier",
            "shapiq_games.uncertainty.TabularUncertaintyExplanation",
        ],
    },
    {
        "id": "s3",
        "lib": "shapiq",
        "title": "Compute contributions",
        "short": "Enumerate or approximate",
        "intro": "How much does each player or combination contribute?",
        "input": "A game, interaction index and optional budget",
        "output": "An exact or estimated explanation",
        "detail": (
            "ExactComputer evaluates all coalitions. An approximator can use a limited budget "
            "of game queries."
        ),
        "tips": "Compare with exact results on a small game before scaling up.",
        "anchors": [
            "shapiq.game_theory.exact.ExactComputer",
            "shapiq.approximator.base.Approximator",
            "shapiq.approximator.shapleig.shapleig.ShaplEIG.approximate_with_variance",
            "shapiq.approximator.regression.kernelshapiq.KernelSHAPIQ",
            "shapiq.explainer.agnostic.AgnosticExplainer.explain_function",
        ],
    },
    {
        "id": "s4",
        "lib": "shapiq",
        "title": "Inspect results",
        "short": "Match player tuples",
        "intro": "Which player tuple does each value in InteractionValues describe?",
        "input": "Computed contributions and their baseline",
        "output": "InteractionValues indexed by player tuple",
        "detail": (
            "InteractionValues keeps the index and player identities together with the signed "
            "contributions."
        ),
        "tips": "Align player tuples and verify index, order and baseline before aggregating.",
        "anchors": [
            "shapiq.interaction_values.InteractionValues",
            "shapiq.interaction_values.InteractionValues.__getitem__",
            "shapiq.interaction_values.InteractionValues.get_n_order",
            "shapiq.interaction_values.aggregate_interaction_values",
            "shapiq.interaction_values.InteractionValuesBatch",
        ],
    },
    {
        "id": "s5",
        "lib": "shapiq",
        "title": "Visualize contributions",
        "short": "Choose a plot",
        "intro": "Where can you see the size, sign and spread of contributions?",
        "input": "An explanation with labels or image regions",
        "output": "A visual representation of contributions",
        "detail": (
            "A plot can emphasize individual contributions or show relationships among players."
        ),
        "tips": "Preserve signs, units and scale when comparing explanations.",
        "anchors": [
            "shapiq.plot.si_graph.si_graph_plot",
            "shapiq.plot.network.network_plot",
            "shapiq.plot.bar.bar_plot",
            "shapiq.plot.waterfall.waterfall_plot",
        ],
    },
    {
        "id": "p0",
        "lib": "probly",
        "title": "Shared probly utilities",
        "short": "Traversal and types",
        "intro": "How can a transformation reach a particular layer of a nested model?",
        "input": "Nested model structures",
        "output": "Reusable traversal and type information",
        "detail": (
            "Traversal utilities help transformations locate parts of a model across backends."
        ),
        "tips": "Check registrations before adding a new traversal rule.",
        "anchors": [
            "pytraverse.core.traverse",
            "pytraverse.core.State",
            "pytraverse.composition.FlexdispatchTraverser",
            "probly.traverse_nn._common.compose",
        ],
    },
    {
        "id": "s0",
        "lib": "shapiq",
        "title": "Shared shapiq utilities",
        "short": "Sets, types and dispatch",
        "intro": "How do shared helpers encode coalitions and select backend operations?",
        "input": "Players, coalitions or optional dependencies",
        "output": "Reusable representations and dispatch rules",
        "detail": (
            "Subset utilities convert player tuples into masks. Lazy dispatch keeps optional "
            "backends separate."
        ),
        "tips": "Preserve the order of players when converting between representations.",
        "anchors": [
            "lazy_dispatch.isinstance.lazy_isinstance",
            "lazy_dispatch.singledispatch.lazydispatch",
            "shapiq.utils.sets.powerset",
            "shapiq.utils.sets.transform_coalitions_to_array",
        ],
    },
]


# Use the implementation's explicit backend where identifiable. A blank
# label is deliberately not a claim that every framework is supported.
_BACKENDS = {
    "torch": "PyTorch",
    "numpy": "NumPy",
    "jax": "JAX",
    "flax": "Flax",
    "sklearn": "scikit-learn",
    "river": "River",
    "huggingface": "Hugging Face",
    "transformers": "Hugging Face",
    "peft": "Hugging Face",
    "weathernext": "JAX",
    "laplace": "PyTorch",
    "tabpfn": "TabPFN",
    "tabpfn_imputer": "TabPFN",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "lightgbm": "LightGBM",
    "torch_geometric": "PyTorch Geometric",
    "torch_uncertainty": "PyTorch",
}


def _backend(module: str, name: str, suffix: str) -> str:
    if suffix in {".cc", ".cpp", ".hpp", ".cxx", ".hxx", ".c", ".h"}:
        return "C++" if suffix not in {".c", ".h"} else "C"
    leaf = module.rsplit(".", 1)[-1].lstrip("_")
    if leaf in _BACKENDS:
        return _BACKENDS[leaf]
    if leaf.startswith(("torch_", "numpy_", "jax_")):
        return _BACKENDS[leaf.partition("_")[0]]
    if module == "shapiq.explainer.utils":
        return {
            "predict_torch": "PyTorch",
            "predict_tensorflow": "TensorFlow",
            "predict_xgboost": "XGBoost",
            "predict_catboost": "CatBoost",
            "is_graph_neural_network": "PyTorch Geometric",
        }.get(name, "")
    if module.startswith("shapiq_games.vision."):
        if leaf in {"vit", "dinov2", "image_text_model"}:
            return "Hugging Face"
        if leaf in {"resnet", "token_removal"}:
            return "PyTorch"
        if leaf in {"batching", "fill", "regions"}:
            return "NumPy"
    if module.startswith(
        (
            "shapiq.graph.conversion",
            "shapiq.graph.explainer",
            "shapiq_benchmark.setups._gnn",
            "shapiq_benchmark.datasets._graph",
        )
    ):
        return "PyTorch Geometric"
    if module.startswith(("shapiq.approximator.shapleig", "probly_benchmark.method_scripts.")):
        return "PyTorch"
    if module.startswith(("shapiq.explainer.nn.", "shapiq_games.nn.")) or module in {
        "shapiq_games.uncertainty",
        "shapiq.explainer.product_kernel.conversion",
        "shapiq_games._training",
        "shapiq.approximator.proxy._models",
        "shapiq.approximator.proxy._routes",
        "shapiq.approximator.proxy.proxyspex",
    }:
        return "scikit-learn"
    if module.startswith("probly_benchmark.") and leaf in {
        "al_estimators",
        "builders",
        "calibrate",
        "calibration",
        "conformalize",
        "conformalize_credal_set",
        "data",
        "models",
        "resnet",
        "train",
        "train_funcs",
        "utils",
    }:
        return "PyTorch"
    if module.startswith("probly.evaluation.active_learning.metrics"):
        return "NumPy" if name.startswith("_numpy_") else ""
    return ""


# A module is the default unit. Narrower rules below handle APIs that
# participate in multiple steps and registrations outside their usual package.
_PROBLY = {
    "calibrator": ("1", "Fit a calibration rule on separate data."),
    "conformal_scores": ("12", "Use scores to calibrate and construct conformal prediction sets."),
    "datasets": ("0", "Provide data for training and evaluation."),
    "decider": ("4", "Reduce a representation to a decision."),
    "evaluation": ("5", "Evaluate whether uncertainty scores help on a downstream task."),
    "integrations": ("2", "Adapt an external model library to a predictive representation."),
    "layers": ("1", "Define a component of the predictor architecture."),
    "lazy_types": ("0", "Resolve implementation types lazily."),
    "losses": ("1", "Define the training objective."),
    "method": ("1", "Provide a method or re-export a transformation."),
    "metrics": ("5", "Score predictions, errors or calibration."),
    "plot": ("5", "Visualize evaluation results."),
    "predictor": ("12", "Connect a transformed predictor to its output semantics."),
    "quantification": ("3", "Measure or decompose uncertainty in a representation."),
    "representation": ("2", "Define a predictive representation and access its components."),
    "representer": ("2", "Build a representation from model outputs."),
    "train": ("1", "Provide model training utilities."),
    "transformation": ("1", "Adapt a predictor or its model structure."),
    "traverse_nn": ("01", "Traverse network layers when transforming a predictor."),
    "utils": ("0", "Share numerical or data utilities across methods."),
}

_REPRESENTATIONS = {
    "conformal_set": "Represent conformal sets or intervals.",
    "credal_set": "Represent a set of possible probability distributions.",
    "distribution": "Represent a probability distribution and its operations.",
    "sample": "Store samples, their weights and the sample axis.",
    "embedding": "Encode inputs as vectors in a feature space.",
    "text_generation": "Represent the output of a text generator.",
}


def _probly_benchmark(area: str, name: str) -> tuple[str, str]:
    if area == "decision" or name == "collect_outputs_decisions_targets":
        return "45", "Derive a class prediction from benchmark outputs."
    if area == "uncertainty" or name.startswith("collect_uncertainties"):
        return "35", "Collect uncertainty scores for comparison."
    if area == "first_order_data" or name.startswith("collect_outputs_targets"):
        return "25", "Collect model predictions for later evaluation."
    if area in {"method_scripts", "al_estimators"}:
        return "15", "Include a specific prediction method in a benchmark."
    if area in {"calibrate", "calibration", "conformal", "conformalize", "conformalize_credal_set"}:
        return "15", "Configure or calibrate a prediction method for benchmarking."
    if area in {"builders", "train", "train_funcs", "models", "resnet", "base", "tune"}:
        return "15", "Build, train or validate models for comparison."
    if area in {"paths", "data", "metadata", "utils", "scripts"}:
        return "05", "Share data and utilities across benchmarks."
    if area in {"", "active_learning", "ood_detection", "selective_prediction", "plot", "plot_al"}:
        return "5", "Compare uncertainty methods on a benchmark task."
    return "", ""


def _probly(module: str, name: str, leaf: str) -> tuple[str, str]:
    root, _, sub = module.partition(".")
    area, _, rel = sub.partition(".")
    group = rel.partition(".")[0]
    if root == "pytraverse":
        return "0", "Traverse nested objects, including network layers."
    if root == "probly_benchmark":
        return _probly_benchmark(area, name)
    if root != "probly":
        return "", ""
    if not area:
        return "0", "Expose the public probly API."
    if area in {"method", "transformation"}:
        if rel == "_sigx_transforms":
            return "01", "Preserve type information when transforming models."
        if group == "laplace":
            return "2", "Register a representer for the Laplace approximation."
        if name == "_" and rel in {
            "ddu._common",
            "deup._common",
            "duq._common",
            "mahalanobis._common",
        }:
            return "4", "Extend the categorical_from_mean decision rule."
        if (
            name == "_"
            and area == "transformation"
            and rel.endswith("._common")
            and group
            in {
                "dirichlet_clipped_exp_one_activation",
                "dirichlet_exp_activation",
                "dirichlet_softplus_activation",
                "posterior_network",
                "natural_posterior_network",
                "interval_classifier",
            }
        ):
            return "2", "Register conversion of method-specific predictions."
        if name == "_" and rel in {
            "het_net._common",
            "vbll._common",
            "g_vbll._common",
            "sngp._common",
        }:
            return "2", "Register a method-specific prediction or representation."
        if name.endswith(
            ("Decomposition", "negative_log_density", "duq_uncertainty", "combine_layer_scores")
        ):
            return "3", "Define a method-specific measure or decomposition."
        if (
            name.endswith(("Representer", "Representation", "_representation", "_predict_raw"))
            or name.startswith(("predict_", "_wrap_"))
            or "categorical_sample" in name
            or "compute_credal_bounds" in name
            or "compute_efficient_credal" in name
            or leaf in {"represent", "predict", "predict_raw"}
        ):
            return "2", "Produce or combine predictions inside a method."
        if name.endswith("Predictor"):
            return "12", "Connect the model to its method-specific output."
        if (
            not name
            and area == "method"
            and rel in {"posterior_network._common", "natural_posterior_network._common"}
        ):
            return "23", "Connect a method's output to its decomposition."
        if (
            not name
            and area == "method"
            and group
            in {
                "ddu",
                "deup",
                "duq",
                "mahalanobis",
                "dare",
                "sngp",
                "evidential",
                "posterior_network",
                "natural_posterior_network",
            }
            and rel
            in {
                group,
                group + "._common",
                "evidential.classification",
                "evidential.classification._common",
            }
        ):
            return "123", "Combine a predictor, representation and decomposition."
    if area == "integrations" and "calibrate" in name:
        return "1", "Calibrate the external model before evaluation."
    if area == "integrations" and group == "transformers":
        return "2", "Extract prediction tensors from a transformer."
    if area == "predictor" and ("predict" in name.lower() and not name.endswith("Predictor")):
        return "2", "Select the prediction routine or convert its output."
    if area == "representation" and group in _REPRESENTATIONS:
        return "2", _REPRESENTATIONS[group]
    if area == "representer" and group == "sampler":
        return "2", "Collect predictions from an ensemble or repeated model evaluations."
    if area == "quantification":
        if group == "decomposition":
            return "3", "Compute the components defined for this representation."
        if group == "measure":
            return "3", "Measure uncertainty in a predictive representation."
    if area == "metrics" and (
        "loss_per_instance" in name or "expected_loss" in name or name == "ScoringRule"
    ):
        return "53", "Evaluate per-instance losses and scoring rule decompositions."
    if area == "evaluation" and group == "active_learning":
        return "5", "Select examples and track learning progress across rounds."
    if area == "plot" and group == "credal":
        return "52", "Compare the geometry of sets of distributions."
    if area == "utils":
        if "entropy" in name:
            return "03", "Provide numerical operations for entropy measures."
        if group == "quantile":
            return "01", "Compute quantiles for calibration."
    return _PROBLY.get(area, ("", ""))


_GAMES = {
    "": "Define players and coalition values across application domains.",
    "_base": "Format coalitions and select the target output.",
    "_tabpfn": "Configure TabPFN for games with missing features.",
    "_training": "Train or evaluate a model for one coalition.",
    "causal": "Measure how the selected covariates affect the estimated effect.",
    "clustering": "Score a clustering on selected features.",
    "ensemble_selection": "Evaluate the ensemble formed by the selected models.",
    "feature_selection": "Train on selected features and score the resulting model.",
    "global_xai": "Measure feature contributions across observations.",
    "graph": "Evaluate a subset of the graph nodes.",
    "kernel": "Define coalition values for product kernels.",
    "language": "Score text with a subset of its tokens.",
    "local_xai": "Evaluate a tabular observation after imputing absent features.",
    "nn": "Use training observations as players in a nearest-neighbor game.",
    "synthetic": "Define controlled values for a synthetic game.",
    "tree": "Define the meaning of absent features for a tree.",
    "uncertainty": "Explain the entropy of a random forest classifier.",
    "unsupervised": "Measure dependence between selected features.",
    "valuation": "Evaluate subsets of training observations or datasets.",
    "vision": "Map visible regions to image or image-text game scores.",
}

_APPROXIMATORS = {
    "": "Estimate interaction indices by querying the game.",
    "base": "Expose the common interface for budgeted approximation.",
    "sampling": "Sample coalitions and track their weights.",
    "marginals": "Estimate marginal contributions on selected subsets.",
    "permutation": "Estimate contributions by sampling player permutations.",
    "montecarlo": "Estimate an index by sampling coalitions.",
    "regression": "Estimate contributions by regression on game values.",
    "shapleig": "Use a Gaussian process to estimate values and their uncertainty.",
    "proxy": "Use a proxy model to estimate contributions.",
    "sparse": "Exploit sparsity in the relevant interactions.",
}

_SHAPIQ_BENCHMARK = {
    "": ("0", "Provide benchmark games, references and evaluation."),
    "benchmark": ("23", "Connect a benchmark game to its reference computation."),
    "computers": ("3", "Compute reference values for comparison."),
    "datasets": ("10", "Load and preprocess benchmark data."),
    "models": ("1", "Choose or fit a model to explain."),
    "optimization": ("1", "Optimize the model for a benchmark game."),
    "setups": ("12", "Set up a benchmark task and its game."),
    "metrics": ("4", "Compare estimated contributions with references or game queries."),
    "runner": ("34", "Run approximation methods and evaluate their estimates."),
}


def _shapiq(module: str, name: str, leaf: str) -> tuple[str, str]:
    root, _, sub = module.partition(".")
    area, _, rel = sub.partition(".")
    group = rel.partition(".")[0]
    if root == "lazy_dispatch":
        return "0", "Load optional modules or dispatch by type."
    if root == "shapiq_benchmark":
        return _SHAPIQ_BENCHMARK.get(area, ("", ""))
    if root == "shapiq_games":
        if area in {"_optional", "typing"}:
            return "0", "Share types or optional imports across games."
        if area == "vision":
            if leaf in {"player_images", "attribution_map", "masked_image"}:
                return "52", "Map players or contributions to image regions."
            if rel in {"_token_removal", "_vit", "_dinov2"}:
                return "2", "Apply region selection to transformer tokens."
            if rel in {"_fill", "_regions", "_superpixels"}:
                return "2", "Partition the image or fill absent regions."
        if area == "synthetic" and (rel == "_moebius" or leaf.startswith("moebius_")):
            return "23", "Compute exact values from the game's Möbius coefficients."
        return ("2", _GAMES[area]) if area in _GAMES else ("", "")
    if root != "shapiq":
        return "", ""
    if area in {"", "typing"}:
        return "0", "Provide public entry points or shared types."
    if area == "utils":
        if group == "saving":
            return "04", "Store or retrieve game and interaction values."
        if group == "sets":
            if name in {"get_explicit_subsets", "split_subsets_budget", "pair_subset_sizes"}:
                return "03", "Allocate the sampling budget across subset sizes."
            if name.startswith("generate_interaction_lookup"):
                return "04", "Map player tuples to entries of the result vector."
            return "0", "Transform subsets and coalition masks."
        return "0", "Share data, import and error-handling utilities."
    if area == "game":
        if leaf == "exact_values":
            return "32", "Compute exact contributions directly from the game."
        if leaf == "compute":
            return "2", "Return uncentered coalition values and a separate baseline."
        if leaf in {"save", "load", "to_json_file", "from_json_file", "save_values", "load_values"}:
            return "20", "Save or restore a game and its coalition scores."
        return "2", "Manage players, coalition scores and centering."
    if area == "imputer":
        return "2", "Specify how absent features affect the model input."
    if area == "explainer":
        if group == "exact":
            return "3", "Evaluate every coalition with ExactComputer."
        if group == "configuration":
            return "13", "Configure a computation method for the requested index."
        if rel == "product_kernel.product_kernel":
            return "3", "Use product kernels to compute explanations."
        if leaf in {"explain", "explain_X", "explain_function", "approximator", "exact_computer"}:
            return "31", "Run an explanation or expose the selected computer."
        if leaf in {"imputer", "baseline_value", "predict"}:
            return "21", "Connect the model to input scoring."
        if group == "nn":
            return "13", "Compute explanations for nearest-neighbor models."
        if group == "agnostic":
            return "12", "Accept a game or callable through the model-agnostic interface."
        return "1", "Configure the model, output and explanation method."
    if area == "game_theory":
        if group == "indices":
            return "13", "Describe available indices and their relationships."
        if group == "aggregation":
            return "34", "Aggregate contributions into a derived index or representation."
        return "3", "Compute indices from game values or Möbius coefficients."
    if area == "approximator":
        return ("3", _APPROXIMATORS[group]) if group in _APPROXIMATORS else ("", "")
    if area == "tree":
        if group in {"base", "conversion", "validation"}:
            return "1", "Read and validate the tree representation."
        if group == "explainer" and leaf in {"__init__", "TreeExplainer", "mode", ""}:
            return "13", "Configure the tree explanation and coordinate computation."
        if group == "subset_layout" or leaf in {"_woodelf_result_to_batch", "_enforce_min_order"}:
            return "34", "Map tree outputs to the corresponding player tuples."
        if group in {
            "interventional",
            "linear",
            "quadrature",
            "cext",
            "precision",
            "treeshapiq",
            "utils",
            "explainer",
            "",
        }:
            return "3", "Compute tree contributions or support their numerical evaluation."
    if area == "graph":
        if group == "imputer":
            return "2", "Replace missing nodes for a graph coalition."
        if group in {"base", "conversion"}:
            return "12", "Prepare graph nodes, edges and neighborhoods for the game."
        if group == "graphshapiq" or leaf in {"explain_function", "explain_X"}:
            return "3", "Use node neighborhoods to compute graph interactions."
        return "13", "Explain a graph neural network."
    if area == "interaction_values":
        if leaf.startswith("plot_"):
            return "54", "Pass stored contributions to a plot."
        if name == "aggregate_interaction_values":
            return "4", "Aggregate matching player tuples across explanations."
        return "4", "Store, filter and combine contributions keyed by player tuple."
    if area == "plot":
        return "5", "Plot contributions and interactions."
    return "", ""


def classify(lib: str, path: str, q: str, kind: str) -> tuple[list[str], str, str]:
    """Return the applicable roles, their rationale and the explicit backend."""
    file = PurePosixPath(path)
    if not file.parts or file.parts[0] != "src" or len(file.parts) < 2:
        return [], "Outside the indexed packages.", ""
    parts = file.with_suffix("").parts[1:]
    module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
    symbol = "" if kind in {"module", "package"} else q.removeprefix(module + ".")
    name = symbol.partition(".")[0]
    leaf = symbol.rpartition(".")[-1]
    backend = _backend(module, name, file.suffix)
    if lib == "probly":
        prefix, (roles, reason) = "p", _probly(module, name, leaf)
    elif lib == "shapiq":
        prefix, (roles, reason) = "s", _shapiq(module, name, leaf)
    else:
        return [], "No phase rules for this project.", backend
    if not roles:
        return [], "No reviewed phase rule for this source area.", backend
    return [prefix + role for role in roles], reason, backend
