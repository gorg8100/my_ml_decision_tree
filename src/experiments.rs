use super::*;

use my_functools::*;
use plotters::{prelude::*, style::full_palette::ORANGE};
use syntree::print::print;

#[test]
fn experiment1_simple_tree() {
    let dataset = vec![
        vec![0., 0.],
        vec![2., 1.],
        vec![3., 1.],
        vec![4., 1.],
        vec![5., 1.],
        vec![6., 0.],
        vec![7., 0.],
        vec![8., 0.],
        vec![9., 1.],
        vec![10., 1.],
        vec![11., 1.],
        vec![12., 1.],
        vec![13., 0.],
        vec![14., 0.],
        vec![15., 0.],
        vec![16., 0.],
        vec![17., 0.],
        vec![18., 0.],
        vec![19., 1.],
    ];
    let mut tree = DecisionTree::new(
        None,
        LossFunction::Entropy,
        PredictionStrategy::MaxFreqClass,
        None,
    );
    tree.train(&dataset);
    tree.draw_structure("graphics/example_tree.svg");
    println!("{}", tree.eval(&dataset, LossFunction::Misclassification));
}

#[test]
fn experiment2_research_depth_tree() {
    let titanic_dataset = load_titanic_dataset();
    let mut val_dots: Vec<(f32, f32)> = vec![];
    let mut train_dots: Vec<(f32, f32)> = vec![];
    for depth in 1..25 {
        let pr_settings = PrePruningSettings::new(Some(depth), None, None, None);
        let mut tree = DecisionTree::new(
            Some(pr_settings),
            LossFunction::Entropy,
            PredictionStrategy::MaxFreqClass,
            None,
        );
        let (train_loss, val_loss) = cross_valid(
            &mut tree,
            &titanic_dataset,
            10,
            LossFunction::Misclassification,
        );
        val_dots.push((depth as f32, val_loss));
        train_dots.push((depth as f32, train_loss));
    }
    draw_point_graphs(
        "graphics/res_depth.png",
        "Влияние max_depth",
        vec![val_dots, train_dots],
        vec![RED, ORANGE],
        vec!["val loss", "train loss"],
        1.0..25.0,
        0.0..0.3,
        (640, 480),
        "max_depth",
        "loss",
    );
}

#[test]
fn experiment3_research_min_samples_split() {
    let titanic_dataset = load_titanic_dataset();
    let mut val_dots: Vec<(f32, f32)> = vec![];
    let mut train_dots: Vec<(f32, f32)> = vec![];
    for min_samples_split in 1..60 {
        let pr_settings = PrePruningSettings::new(None, Some(min_samples_split), None, None);
        let mut tree = DecisionTree::new(
            Some(pr_settings),
            LossFunction::Entropy,
            PredictionStrategy::MaxFreqClass,
            None,
        );
        let (train_loss, val_loss) = cross_valid(
            &mut tree,
            &titanic_dataset,
            10,
            LossFunction::Misclassification,
        );
        println!("train {} val {}", train_loss, val_loss);
        val_dots.push((min_samples_split as f32, val_loss));
        train_dots.push((min_samples_split as f32, train_loss));
    }
    draw_point_graphs(
        "graphics/res_min_samples_split.png",
        "Влияние min_samples_split",
        vec![val_dots, train_dots],
        vec![RED, ORANGE],
        vec!["val", "train"],
        1.0..60.0,
        0.0..0.3,
        (800, 480),
        "min_samples_split",
        "loss",
    );
}

#[test]
fn experiment4_res_min_samples_leaf() {
    let titanic_dataset = load_titanic_dataset();
    let mut val_dots: Vec<(f32, f32)> = vec![];
    let mut train_dots: Vec<(f32, f32)> = vec![];
    for min_samples_leaf in 1..50 {
        let pr_settings = PrePruningSettings::new(None, None, Some(min_samples_leaf), None);
        let mut tree = DecisionTree::new(
            Some(pr_settings),
            LossFunction::Entropy,
            PredictionStrategy::MaxFreqClass,
            None,
        );
        let (train_loss, val_loss) = cross_valid(
            &mut tree,
            &titanic_dataset,
            10,
            LossFunction::Misclassification,
        );
        println!("train {} val {}", train_loss, val_loss);
        val_dots.push((min_samples_leaf as f32, val_loss));
        train_dots.push((min_samples_leaf as f32, train_loss));
    }
    draw_point_graphs(
        "graphics/res_min_samples_leaf.png",
        "Влияние min_samples_leaf",
        vec![val_dots, train_dots],
        vec![RED, ORANGE],
        vec!["val", "train"],
        1.0..50.0,
        0.0..0.3,
        (800, 480),
        "min_samples_leaf",
        "loss",
    );
}

#[test]
fn experiment5_res_min_impurity_decrease() {
    let titanic_dataset = load_titanic_dataset();
    let mut val_dots: Vec<(f32, f32)> = vec![];
    let mut train_dots: Vec<(f32, f32)> = vec![];
    for min_impurity_decrease in 1..30 {
        let g: f32 = min_impurity_decrease as f32 / 100.;
        let pr_settings = PrePruningSettings::new(None, None, None, Some(g));
        let mut tree = DecisionTree::new(
            Some(pr_settings),
            LossFunction::Entropy,
            PredictionStrategy::MaxFreqClass,
            None,
        );
        let (train_loss, val_loss) = cross_valid(
            &mut tree,
            &titanic_dataset,
            10,
            LossFunction::Misclassification,
        );
        println!("train {} val {}", train_loss, val_loss);
        val_dots.push((g, val_loss));
        train_dots.push((g, train_loss));
    }
    draw_point_graphs(
        "graphics/res_min_impurity_decrease.png",
        "Влияние min_impurity_decrease",
        vec![val_dots, train_dots],
        vec![RED, ORANGE],
        vec!["val", "train"],
        0.0..0.3,
        0.0..0.4,
        (640, 480),
        "min_impurity_decrease",
        "loss",
    );
}

#[test]
fn random_forest_hyperparameter_selection() {
    let titanic_dataset = load_titanic_dataset();
    let mut best_depth = 0;
    let mut best_n_features = 0;
    let mut best_number_trees = 0;
    let mut best_train_loss = 0.;
    let mut best_val_loss = 10000.;
    for depth in 1..20 {
        for n_features in 1..7 {
            for number_trees in vec![300, 350, 400, 450, 500] {
                let pr_settings = PrePruningSettings::new(Some(depth), None, None, None);
                let mut random_forest = RandomForest::new(
                    Some(pr_settings),
                    LossFunction::Entropy,
                    PredictionStrategy::MaxFreqClass,
                    n_features,
                    number_trees,
                );
                let (train_loss, val_loss) = cross_valid(
                    &mut random_forest,
                    &titanic_dataset,
                    10,
                    LossFunction::Misclassification,
                );
                if val_loss < best_val_loss {
                    best_depth = depth;
                    best_n_features = n_features;
                    best_number_trees = number_trees;
                    best_train_loss = train_loss;
                    best_val_loss = val_loss;
                    println!("=========================");
                    println!("best_depth: {}", best_depth);
                    println!("best_n_features: {}", best_n_features);
                    println!("best_number_trees: {}", best_number_trees);
                    println!("best_train_loss: {}", best_train_loss);
                    println!("best_val_loss: {}", best_val_loss);
                }
            }
        }
    }
    println!("*******************");
    println!("RF result:");
    println!("best_depth: {}", best_depth);
    println!("best_n_features: {}", best_n_features);
    println!("best_number_trees: {}", best_number_trees);
    println!("best_train_loss: {}", best_train_loss);
    println!("best_val_loss: {}", best_val_loss);
}

#[test]
fn experiment6_rf_n_features() {
    let titanic_dataset = load_titanic_dataset();
    let mut val_dots: Vec<(f32, f32)> = vec![];
    let mut train_dots: Vec<(f32, f32)> = vec![];
    let depth = 7;
    let number_trees = 350;
    for n_features in 1..7 {
        let pr_settings = PrePruningSettings::new(Some(depth), None, None, None);
        let mut random_forest = RandomForest::new(
            Some(pr_settings),
            LossFunction::Entropy,
            PredictionStrategy::MaxFreqClass,
            n_features,
            number_trees,
        );
        let (train_loss, val_loss) = cross_valid(
            &mut random_forest,
            &titanic_dataset,
            10,
            LossFunction::Misclassification,
        );
        println!("train {} val {}", train_loss, val_loss);
        val_dots.push((n_features as f32, val_loss));
        train_dots.push((n_features as f32, train_loss));
    }
    draw_point_graphs(
        "graphics/res_rf_n_features.png",
        "Влияние n_features на случайный лес",
        vec![val_dots, train_dots],
        vec![RED, ORANGE],
        vec!["val", "train"],
        0.0..7.0,
        0.0..0.3,
        (640, 480),
        "n_features",
        "loss",
    );
}

#[test]
fn experiment7_rf_n_number_trees() {
    let titanic_dataset = load_titanic_dataset();
    let mut val_dots: Vec<(f32, f32)> = vec![];
    let mut train_dots: Vec<(f32, f32)> = vec![];
    let depth = 7;
    let n_features = 5;
    for number_trees in vec![250, 300, 350, 400, 450] {
        let pr_settings = PrePruningSettings::new(Some(depth), None, None, None);
        let mut random_forest = RandomForest::new(
            Some(pr_settings),
            LossFunction::Entropy,
            PredictionStrategy::MaxFreqClass,
            n_features,
            number_trees,
        );
        let (train_loss, val_loss) = cross_valid(
            &mut random_forest,
            &titanic_dataset,
            10,
            LossFunction::Misclassification,
        );
        println!("train {} val {}", train_loss, val_loss);
        val_dots.push((number_trees as f32, val_loss));
        train_dots.push((number_trees as f32, train_loss));
    }
    draw_point_graphs(
        "graphics/res_rf_number_trees.png",
        "Влияние number_trees на случайный лес",
        vec![val_dots, train_dots],
        vec![RED, ORANGE],
        vec!["val", "train"],
        240.0..460.0,
        0.0..0.3,
        (640, 480),
        "number_trees",
        "loss",
    );
}

#[test]
fn gradient_boosting_hyperparameter_selection() {
    let dataset = load_boston_dataset();
    let mut best_depth = 0;
    let mut best_number_trees = 0;
    let mut best_train_loss = 0.;
    let mut best_val_loss = -1.;
    for depth in 1..20 {
        for number_trees in vec![100, 150, 200, 250, 300] {
            let pr_settings = PrePruningSettings::new(Some(depth), None, None, None);
            let mut gradient_boost =
                RegressionGradientBoosting::new(Some(pr_settings), number_trees);
            let (train_loss, val_loss) =
                cross_valid(&mut gradient_boost, &dataset, 15, LossFunction::MSE);
            if val_loss < best_val_loss || best_val_loss == -1. {
                best_depth = depth;
                best_number_trees = number_trees;
                best_train_loss = train_loss;
                best_val_loss = val_loss;
                println!("=========================");
                println!("best_depth: {}", best_depth);
                println!("best_number_trees: {}", best_number_trees);
                println!("best_train_loss: {}", best_train_loss);
                println!("best_val_loss: {}", best_val_loss);
            }
        }
    }
    println!("*******************");
    println!("GB result:");
    println!("best_depth: {}", best_depth);
    println!("best_number_trees: {}", best_number_trees);
    println!("best_train_loss: {}", best_train_loss);
    println!("best_val_loss: {}", best_val_loss);
}

#[test]
fn experiment8_gb_n_number_trees() {
    let dataset = load_boston_dataset();
    let mut val_dots: Vec<(f32, f32)> = vec![];
    let mut train_dots: Vec<(f32, f32)> = vec![];
    let depth = 1;
    for number_trees in vec![50, 100, 150, 200, 250, 300, 350, 400] {
        let pr_settings = PrePruningSettings::new(Some(depth), None, None, None);
        let mut gradient_boost = RegressionGradientBoosting::new(Some(pr_settings), number_trees);
        let (train_loss, val_loss) =
            cross_valid(&mut gradient_boost, &dataset, 15, LossFunction::MSE);
        println!("train {} val {}", train_loss, val_loss);
        val_dots.push((number_trees as f32, val_loss));
        train_dots.push((number_trees as f32, train_loss));
    }
    draw_point_graphs(
        "graphics/res_gb_number_trees.png",
        "Влияние number_trees на бустинг",
        vec![val_dots, train_dots],
        vec![RED, ORANGE],
        vec!["val", "train"],
        40.0..410.0,
        0.0..9.0,
        (640, 480),
        "number_trees",
        "loss",
    );
}
