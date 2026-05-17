mod loss_functions;
mod my_functools;
pub mod experiments;

use loss_functions::*;
use my_functools::*;
use ordered_float::OrderedFloat;
use rand::seq::SliceRandom;
use rand::{Rng, rng};
use std::collections::{HashMap, btree_map::Range};
use syntree::Builder;
use syntree_layout::{Layouter, Visualize};

#[derive(Copy, Clone, Debug, PartialEq)]
enum DecisiveStumpClasses {
    Leaf,
    Node,
}

#[derive(PartialEq, Debug)]
struct DecisiveStump {
    feature: usize,
    partition: f32,
    class: DecisiveStumpClasses,
    prediction: f32,
    loss: f32,
    nodes: (Option<Box<DecisiveStump>>, Option<Box<DecisiveStump>>),
}

impl DecisiveStump {
    fn new(
        feature: usize,
        partition: f32,
        class: DecisiveStumpClasses,
        left_node: Option<Box<DecisiveStump>>,
        right_node: Option<Box<DecisiveStump>>,
        prediction: f32,
        loss: f32,
    ) -> DecisiveStump {
        DecisiveStump {
            feature: feature,
            partition: partition,
            class: class,
            nodes: (left_node, right_node),
            prediction: prediction,
            loss,
        }
    }

    fn create_leaf(prediction: f32, loss: f32) -> DecisiveStump {
        DecisiveStump {
            feature: 0,
            partition: 0.,
            class: DecisiveStumpClasses::Leaf,
            nodes: (None, None),
            prediction: prediction,
            loss,
        }
    }

    fn create_vis_builder<'a>(&self, tree: &'a mut Builder<TreeNodeTextField>) {
        tree.open(TreeNodeTextField::Class(self.class)).unwrap();
        if self.class == DecisiveStumpClasses::Node {
            tree.open(TreeNodeTextField::Feature(self.feature)).unwrap();
            tree.open(TreeNodeTextField::Partition(self.partition))
                .unwrap();
        }
        tree.open(TreeNodeTextField::Loss(self.loss)).unwrap();
        tree.open(TreeNodeTextField::Prediction(self.prediction))
            .unwrap();
    }

    fn close_vis_builder(&self, tree: &mut Builder<TreeNodeTextField>) {
        tree.close().unwrap();
        if self.class == DecisiveStumpClasses::Node {
            tree.close().unwrap();
            tree.close().unwrap();
        }
        tree.close().unwrap();
        tree.close().unwrap();
    }

    fn predict(&self, sample: &[f32]) -> f32 {
        Self::predict_step(sample, self)
    }

    fn predict_step(sample: &[f32], node: &DecisiveStump) -> f32 {
        if node.class == DecisiveStumpClasses::Leaf {
            return node.prediction;
        }
        let next_nodes = &node.nodes;
        let left_node = next_nodes.0.as_ref().unwrap(); // &Box<DecisiveStump>
        let right_node = next_nodes.1.as_ref().unwrap();
        if sample[node.feature] <= node.partition {
            return Self::predict_step(sample, left_node);
        } else {
            return Self::predict_step(sample, right_node);
        }
    }

    fn eval(&self, dataset: &Vec<Vec<f32>>, loss_function: LossFunction) -> f32 {
        let mut y: Vec<f32> = vec![];
        let mut y_true: Vec<f32> = vec![];
        for row in dataset {
            y_true.push(*row.last().unwrap());
            y.push(self.predict(&row[..row.len() - 1]));
        }
        return calculate_classic_loss(&y, &y_true, loss_function);
    }

    fn nodes_to_leaf(&mut self) {
        if self.class == DecisiveStumpClasses::Leaf {
            return;
        }
        let nodes = &mut self.nodes;
        nodes.0.as_mut().unwrap().nodes_to_leaf();
        nodes.1.as_mut().unwrap().nodes_to_leaf();
        self.class = DecisiveStumpClasses::Leaf;
    }

    fn restore_node(&mut self) -> bool {
        if self.class == DecisiveStumpClasses::Leaf {
            if self.nodes != (None, None) {
                self.class = DecisiveStumpClasses::Node;
                return true;
            }
            return false;
        }
        let nodes = &mut self.nodes;
        let mut restore_result: bool;
        restore_result = nodes.0.as_mut().unwrap().restore_node();
        if !restore_result {
            restore_result = nodes.1.as_mut().unwrap().restore_node();
        }
        return restore_result;
    }

    fn deep_copy(&self) -> DecisiveStump {
        if self.class == DecisiveStumpClasses::Leaf {
            return Self::create_leaf(self.prediction, self.loss);
        }
        let nodes = &self.nodes;
        return Self::new(
            self.feature,
            self.partition,
            self.class,
            Some(Box::new(nodes.0.as_ref().unwrap().deep_copy())),
            Some(Box::new(nodes.1.as_ref().unwrap().deep_copy())),
            self.prediction,
            self.loss,
        );
    }
}

#[derive(Copy, Clone)]
pub struct PrePruningSettings {
    max_depth: Option<usize>,
    min_samples_split: Option<usize>,
    min_samples_leaf: Option<usize>,
    min_impurity_decrease: Option<f32>,
}

impl PrePruningSettings {
    pub fn new(
        max_depth: Option<usize>,
        min_samples_split: Option<usize>,
        min_samples_leaf: Option<usize>,
        min_impurity_decrease: Option<f32>,
    ) -> Self {
        Self {
            max_depth,
            min_samples_split,
            min_samples_leaf,
            min_impurity_decrease,
        }
    }
}

#[derive(Copy, Clone, PartialEq)]
pub enum LossFunction {
    MSE,
    SSE,
    Misclassification,
    Entropy,
    Gini,
}

#[derive(PartialEq)]
pub enum LossFunctionType {
    Regression,
    Classification,
}

#[derive(PartialEq, Copy, Clone)]
pub enum PredictionStrategy {
    Average,
    MaxFreqClass,
}

pub struct DecisionTree {
    pre_pruning_settings: Option<PrePruningSettings>,
    number_leafs: usize,
    loss_function: LossFunction,
    loss_function_type: LossFunctionType,
    prediction_strategy: PredictionStrategy,
    structure: DecisiveStump,
    n_features: Option<usize>,
}

impl MLModelInterface for DecisionTree {
    fn train(&mut self, dataset: &Vec<Vec<f32>>) {
        let mut dataset_view: Vec<&Vec<f32>> = vec![];
        for row in dataset {
            dataset_view.push(row);
        }
        self.number_leafs = 0;
        self.structure = self.building_decisive_stump(&mut dataset_view, 1, 0.);
    }

    fn predict(&self, sample: &[f32]) -> f32 {
        self.structure.predict(sample)
    }

    fn eval(&self, dataset: &Vec<Vec<f32>>, loss_function: LossFunction) -> f32 {
        self.structure.eval(dataset, loss_function)
    }
}

impl DecisionTree {
    pub fn new(
        pre_pruning_settings: Option<PrePruningSettings>,
        loss_function: LossFunction,
        prediction_strategy: PredictionStrategy,
        n_features: Option<usize>,
    ) -> DecisionTree {
        let loss_function_type: LossFunctionType;
        if loss_function == LossFunction::MSE || loss_function == LossFunction::SSE {
            loss_function_type = LossFunctionType::Regression;
        } else {
            loss_function_type = LossFunctionType::Classification;
        }

        DecisionTree {
            pre_pruning_settings,
            number_leafs: 0,
            loss_function,
            loss_function_type,
            prediction_strategy,
            structure: DecisiveStump::new(0, 0.0, DecisiveStumpClasses::Leaf, None, None, 0., 0.),
            n_features,
        }
    }

    fn train_from_slice(&mut self, dataset: &mut [&Vec<f32>]) {
        self.number_leafs = 0;
        self.structure = self.building_decisive_stump(dataset, 1, 0.);
    }

    pub fn draw_structure(&self, file: &str) {
        let mut tree = Builder::new();
        self.draw_node(&mut tree, &self.structure, true);
        self.structure.close_vis_builder(&mut tree);
        let tree = tree.build().unwrap();
        Layouter::new(&tree)
            .with_file_path(file)
            .embed_with_visualize()
            .unwrap()
            .write()
            .unwrap();
    }

    fn draw_node(&self, tree: &mut Builder<TreeNodeTextField>, node: &DecisiveStump, root: bool) {
        node.create_vis_builder(tree);

        if let Some(left) = &node.nodes.0 {
            self.draw_node(tree, left, false);
        }
        if let Some(right) = &node.nodes.1 {
            self.draw_node(tree, right, false);
        }

        if !root {
            node.close_vis_builder(tree);
        }
    }

    fn create_leaf(
        &mut self,
        dataset_view: &[&Vec<f32>],
        sum_y: f32,
        sum_sq: f32,
        class_distribution: HashMap<OrderedFloat<f32>, usize>,
        current_score: f32,
    ) -> DecisiveStump {
        self.number_leafs += 1;
        return DecisiveStump::create_leaf(
            self.make_prediction_value(
                dataset_view,
                sum_y,
                sum_sq,
                class_distribution,
                dataset_view.len(),
            ),
            current_score,
        );
    }

    fn building_decisive_stump(
        &mut self,
        dataset_view: &mut [&Vec<f32>],
        depth: usize,
        previos_score: f32,
    ) -> DecisiveStump {
        let sum_y: f32;
        let sum_sq: f32;
        let class_distribution: HashMap<OrderedFloat<f32>, usize>;
        let current_score: f32;
        (current_score, sum_y, sum_sq, class_distribution) =
            self.calculation_loss_function(dataset_view);
        if self.stopping_criterion(dataset_view, depth, previos_score, current_score) {
            return self.create_leaf(
                dataset_view,
                sum_y,
                sum_sq,
                class_distribution,
                current_score,
            );
        }

        let mut best_feature: usize = 0;
        let mut best_partition: f32 = 0.;
        let mut best_gain: f32 = -999.;
        let mut best_border: usize = 0;
        let mut was_split: bool = false;
        let mut border: usize;
        let mut current_partition: f32;
        let mut current_gain: f32;
        let mut current_was_split: bool;
        let features_list: Vec<usize>;
        match self.n_features {
            Some(n_features) => {
                if n_features == 0 || n_features > dataset_view[0].len() - 1 {
                    panic!("invalid n_features value");
                }
                let mut all_features_list: Vec<usize> = (0..dataset_view[0].len() - 1).collect();
                let mut rng = rng();
                all_features_list.shuffle(&mut rng);
                features_list = all_features_list[..n_features].to_vec();
            }
            None => {
                features_list = (0..dataset_view[0].len() - 1).collect();
            }
        }
        for feature in features_list {
            dataset_view.sort_by(|a, b| a[feature].total_cmp(&b[feature]));
            (current_gain, current_partition, border, current_was_split) = self
                .find_best_split_feature(
                    dataset_view,
                    feature,
                    current_score,
                    sum_y,
                    sum_sq,
                    &class_distribution,
                );
            if !current_was_split {
                continue;
            }
            if !was_split || current_gain > best_gain {
                was_split = true;
                best_gain = current_gain;
                best_partition = current_partition;
                best_feature = feature;
                best_border = border;
            }
        }

        if !was_split {
            return self.create_leaf(
                dataset_view,
                sum_y,
                sum_sq,
                class_distribution,
                current_score,
            );
        }

        dataset_view.sort_by(|a, b| a[best_feature].total_cmp(&b[best_feature]));
        DecisiveStump::new(
            best_feature,
            best_partition,
            DecisiveStumpClasses::Node,
            Some(Box::new(self.building_decisive_stump(
                &mut dataset_view[..best_border],
                depth + 1,
                current_score,
            ))),
            Some(Box::new(self.building_decisive_stump(
                &mut dataset_view[best_border..],
                depth + 1,
                current_score,
            ))),
            self.make_prediction_value(
                dataset_view,
                sum_y,
                sum_sq,
                class_distribution,
                dataset_view.len(),
            ),
            current_score,
        )
    }

    fn find_best_split_feature(
        &self,
        dataset_view: &[&Vec<f32>],
        feature: usize,
        current_score: f32,
        sum_y: f32,
        sum_sq: f32,
        class_distribution: &HashMap<OrderedFloat<f32>, usize>,
    ) -> (f32, f32, usize, bool) {
        let mut best_partition: f32 = 0.;
        let mut best_gain: f32 = 0.;
        let mut was_split = false;
        let mut best_border: usize = 0;
        let mut left_sum_y: f32 = 0.;
        let mut left_sum_sq: f32 = 0.;
        let mut left_class_distribution: HashMap<OrderedFloat<f32>, usize> = Default::default();
        let mut left_n: usize = 0;
        let mut right_sum_y: f32 = sum_y;
        let mut right_sum_sq: f32 = sum_sq;
        let mut right_class_distribution: HashMap<OrderedFloat<f32>, usize> =
            class_distribution.clone();
        let mut right_n: usize = dataset_view.len();
        let n = dataset_view.len();
        for row in 0..dataset_view.len() - 1 {
            let y = *dataset_view[row].last().unwrap();
            left_n += 1;
            right_n -= 1;
            if self.loss_function_type == LossFunctionType::Regression {
                left_sum_y += y;
                left_sum_sq += y.powi(2);
                right_sum_y -= y;
                right_sum_sq -= y.powi(2);
            } else {
                class_distribution_update(&mut left_class_distribution, y);
                class_distribution_decrease(&mut right_class_distribution, y);
            }
            if dataset_view[row][feature] == dataset_view[row + 1][feature] {
                continue;
            }
            let left_loss: f32 = self.fast_calculation_loss_function(
                left_sum_y,
                left_sum_sq,
                &left_class_distribution,
                left_n,
            );
            let right_loss: f32 = self.fast_calculation_loss_function(
                right_sum_y,
                right_sum_sq,
                &right_class_distribution,
                right_n,
            );
            let gain = current_score
                - (left_n as f32 / n as f32) * left_loss
                - (right_n as f32 / n as f32) * right_loss;

            if let Option::Some(pre_pruning_settings) = &self.pre_pruning_settings {
                if let Option::Some(min_samples_leaf) = pre_pruning_settings.min_samples_leaf {
                    if left_n < min_samples_leaf || right_n < min_samples_leaf {
                        continue;
                    }
                }
                if let Option::Some(min_impurity_decrease) =
                    pre_pruning_settings.min_impurity_decrease
                {
                    if gain < min_impurity_decrease {
                        continue;
                    }
                }
            }
            if !was_split || gain > best_gain {
                was_split = true;
                best_gain = gain;
                best_partition = dataset_view[row][feature];
                best_border = row;
            }
        }
        (best_gain, best_partition, best_border + 1, was_split)
    }

    fn stopping_criterion(
        &self,
        dataset_view: &[&Vec<f32>],
        depth: usize,
        previos_score: f32,
        current_score: f32,
    ) -> bool {
        if current_score == 0. || dataset_view.len() == 0 {
            return true;
        }
        if let Option::Some(pre_pruning_settings) = &self.pre_pruning_settings {
            if let Option::Some(max_depth) = pre_pruning_settings.max_depth {
                if depth > max_depth {
                    return true;
                }
            }
            if let Option::Some(min_samples_split) = pre_pruning_settings.min_samples_split {
                if dataset_view.len() < min_samples_split {
                    return true;
                }
            }
        }
        return false;
    }

    fn calculation_loss_function(
        &self,
        dataset_view: &[&Vec<f32>],
    ) -> (f32, f32, f32, HashMap<OrderedFloat<f32>, usize>) {
        let mut sum_y: f32 = 0.;
        let mut sum_sq: f32 = -1.;
        let score: f32;
        let mut class_distribution: HashMap<OrderedFloat<f32>, usize> = Default::default();
        let n = dataset_view.len();
        match self.loss_function {
            LossFunction::SSE => {
                sum_sq = 0.;
                (sum_y, sum_sq) = all_params_mse_sse_loss(dataset_view);
                score = sse_loss(sum_y, sum_sq, n);
                return (score, sum_y, sum_sq, class_distribution);
            }
            LossFunction::MSE => {
                sum_sq = 0.;
                (sum_y, sum_sq) = all_params_mse_sse_loss(dataset_view);
                score = mse_loss(sum_y, sum_sq, n);
                return (score, sum_y, sum_sq, class_distribution);
            }
            LossFunction::Misclassification => {
                class_distribution = all_params_miscl_entr_gini_loss(dataset_view);
                score = misclassification_loss(&class_distribution, n);
                return (score, sum_y, sum_sq, class_distribution);
            }
            LossFunction::Entropy => {
                class_distribution = all_params_miscl_entr_gini_loss(dataset_view);
                score = entropy_loss(&class_distribution, n);
                return (score, sum_y, sum_sq, class_distribution);
            }
            LossFunction::Gini => {
                class_distribution = all_params_miscl_entr_gini_loss(dataset_view);
                score = gini_loss(&class_distribution, n);
                return (score, sum_y, sum_sq, class_distribution);
            }
        }
    }

    fn fast_calculation_loss_function(
        &self,
        sum_y: f32,
        sum_sq: f32,
        class_distribution: &HashMap<OrderedFloat<f32>, usize>,
        n: usize,
    ) -> f32 {
        match self.loss_function {
            LossFunction::SSE => {
                return sse_loss(sum_y, sum_sq, n);
            }
            LossFunction::MSE => {
                return mse_loss(sum_y, sum_sq, n);
            }
            LossFunction::Misclassification => {
                return misclassification_loss(class_distribution, n);
            }
            LossFunction::Entropy => {
                return entropy_loss(class_distribution, n);
            }
            LossFunction::Gini => {
                return gini_loss(class_distribution, n);
            }
        }
    }

    fn make_prediction_value(
        &self,
        dataset_view: &[&Vec<f32>],
        mut sum_y: f32,
        mut sum_sq: f32,
        mut class_distribution: HashMap<OrderedFloat<f32>, usize>,
        n: usize,
    ) -> f32 {
        match self.prediction_strategy {
            PredictionStrategy::Average => {
                if self.loss_function_type != LossFunctionType::Regression {
                    (sum_y, sum_sq) = all_params_mse_sse_loss(dataset_view);
                }
                return sum_y / n as f32;
            }
            PredictionStrategy::MaxFreqClass => {
                if self.loss_function_type != LossFunctionType::Classification {
                    class_distribution = all_params_miscl_entr_gini_loss(dataset_view);
                }
                return max_freq_distribution_class(&class_distribution);
            }
        }
    }

    pub fn forward_stepwise_post_pruning(
        &mut self,
        dataset: &Vec<Vec<f32>>,
        acceptable_deterioration: Option<f32>,
        loss_function: LossFunction,
    ) {
        let mut best_loss = self.eval(dataset, loss_function);
        let mut best_tree: Option<DecisiveStump> = None;

        self.structure.nodes_to_leaf();
        loop {
            if !self.structure.restore_node() {
                break;
            }
            let new_loss = self.eval(dataset, loss_function);
            if new_loss < best_loss {
                best_loss = new_loss;
                best_tree = Some(self.structure.deep_copy());
            }
        }
        if let Option::Some(tree) = best_tree {
            self.structure = tree;
        }
    }
}

pub trait MLModelInterface {
    fn train(&mut self, dataset: &Vec<Vec<f32>>);
    fn predict(&self, sample: &[f32]) -> f32;
    fn eval(&self, dataset: &Vec<Vec<f32>>, loss_function: LossFunction) -> f32;
}

pub fn cross_valid(
    model: &mut impl MLModelInterface,
    dataset: &Vec<Vec<f32>>,
    k: usize,
    loss_function: LossFunction,
) -> (f32, f32) {
    let mut valid_losses: Vec<f32> = vec![];
    let mut train_losses: Vec<f32> = vec![];
    let k_dataset_len = dataset.len() / k;
    for i in 0..k {
        let val_dataset = dataset[i * k_dataset_len..(i + 1) * k_dataset_len].to_vec();
        let train_dataset = [
            &dataset[..i * k_dataset_len],
            &dataset[(i + 1) * k_dataset_len..],
        ]
        .concat();
        model.train(&train_dataset);
        train_losses.push(model.eval(&train_dataset, loss_function));
        valid_losses.push(model.eval(&val_dataset, loss_function));
    }
    (vec_aver(&train_losses), vec_aver(&valid_losses))
}

pub struct RandomForest {
    pre_pruning_settings: Option<PrePruningSettings>,
    loss_function: LossFunction,
    prediction_strategy: PredictionStrategy,
    n_features: usize,
    forest: Vec<DecisionTree>,
    number_trees: usize,
}

impl MLModelInterface for RandomForest {
    fn train(&mut self, dataset: &Vec<Vec<f32>>) {
        let mut local_dataset: Vec<&Vec<f32>> = vec![];
        for _ in 0..self.number_trees {
            rand_sub_rep(dataset, &mut local_dataset);
            let mut tree = DecisionTree::new(
                self.pre_pruning_settings,
                self.loss_function,
                self.prediction_strategy,
                Some(self.n_features),
            );
            tree.train_from_slice(&mut local_dataset);
            self.forest.push(tree);
        }
    }

    fn predict(&self, sample: &[f32]) -> f32 {
        let mut all_predicts: Vec<f32> = vec![];
        for tree in &self.forest {
            all_predicts.push(tree.predict(sample));
        }
        match self.prediction_strategy {
            PredictionStrategy::Average => {
                return vec_aver(&all_predicts);
            }
            PredictionStrategy::MaxFreqClass => {
                return max_freq_class(&all_predicts);
            }
        }
    }

    fn eval(&self, dataset: &Vec<Vec<f32>>, loss_function: LossFunction) -> f32 {
        let mut y: Vec<f32> = vec![];
        let mut y_true: Vec<f32> = vec![];
        for row in dataset {
            y_true.push(*row.last().unwrap());
            y.push(self.predict(&row[..row.len() - 1]));
        }
        return calculate_classic_loss(&y, &y_true, loss_function);
    }
}

impl RandomForest {
    pub fn new(
        pre_pruning_settings: Option<PrePruningSettings>,
        loss_function: LossFunction,
        prediction_strategy: PredictionStrategy,
        n_features: usize,
        number_trees: usize,
    ) -> Self {
        Self {
            pre_pruning_settings,
            loss_function,
            prediction_strategy,
            n_features,
            forest: vec![],
            number_trees,
        }
    }
}

pub struct RegressionGradientBoosting {
    pre_pruning_settings: Option<PrePruningSettings>,
    number_trees: usize,
    models: Vec<DecisionTree>,
    initial_prediction: f32,
}

impl MLModelInterface for RegressionGradientBoosting {
    fn train(&mut self, dataset: &Vec<Vec<f32>>) {
        self.initial_prediction = dataset_y_aver(dataset);
        let mut new_dataset: Vec<Vec<f32>> = vec![];
        for row in dataset {
            let mut new_row = row.clone();
            *new_row.last_mut().unwrap() -= self.initial_prediction;
            new_dataset.push(new_row);
        }
        for _ in 0..self.number_trees {
            let mut tree = DecisionTree::new(
                self.pre_pruning_settings,
                LossFunction::MSE,
                PredictionStrategy::Average,
                None,
            );
            tree.train(&mut new_dataset);
            self.models.push(tree);
            self.create_new_dataset(dataset, &mut new_dataset);
        }
    }

    fn predict(&self, sample: &[f32]) -> f32 {
        let mut all_predicts: Vec<f32> = vec![];
        for tree in &self.models {
            all_predicts.push(tree.predict(sample));
        }
        return self.initial_prediction + all_predicts.iter().sum::<f32>();
    }

    fn eval(&self, dataset: &Vec<Vec<f32>>, loss_function: LossFunction) -> f32 {
        let mut y: Vec<f32> = vec![];
        let mut y_true: Vec<f32> = vec![];
        for row in dataset {
            y_true.push(*row.last().unwrap());
            y.push(self.predict(&row[..row.len() - 1]));
        }
        return calculate_classic_loss(&y, &y_true, loss_function);
    }
}

impl RegressionGradientBoosting {
    pub fn new(pre_pruning_settings: Option<PrePruningSettings>, number_trees: usize) -> Self {
        Self {
            pre_pruning_settings,
            number_trees,
            models: vec![],
            initial_prediction: 0.0,
        }
    }

    fn create_new_dataset(&self, dataset: &Vec<Vec<f32>>, new_dataset: &mut Vec<Vec<f32>>) {
        for index in 0..new_dataset.len() {
            let new_dataset_row = &mut new_dataset[index];
            let dataset_row = &dataset[index];
            let predict = self.predict(&dataset_row[..dataset_row.len() - 1]);
            let y_true = *dataset_row.last().unwrap();
            *new_dataset_row.last_mut().unwrap() = y_true - predict;
        }
    }
}
