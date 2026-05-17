use super::*;

use ordered_float::OrderedFloat;
use plotters::{element, prelude::*};
use rand::{Rng, RngExt};
use std::collections::HashMap;
use std::fmt;
use csv::Reader;

pub fn percentage_change(base: f32, a: f32) -> f32 {
    (a - base).abs() / base
}

pub fn class_distribution_update(
    class_distribution: &mut HashMap<OrderedFloat<f32>, usize>,
    key: f32,
) {
    let _key = OrderedFloat(key);
    if class_distribution.contains_key(&_key) {
        class_distribution.insert(_key, class_distribution[&_key] + 1);
    } else {
        class_distribution.insert(_key, 1);
    }
}

pub fn class_distribution_decrease(
    class_distribution: &mut HashMap<OrderedFloat<f32>, usize>,
    key: f32,
) {
    let _key = OrderedFloat(key);
    class_distribution.insert(_key, class_distribution[&_key] - 1);
    if class_distribution[&_key] == 0 {
        class_distribution.remove(&_key);
    }
}

#[derive(Copy, Clone)]
pub enum TreeNodeTextField {
    Feature(usize),
    Partition(f32),
    Class(DecisiveStumpClasses),
    Prediction(f32),
    Loss(f32),
}

impl Visualize for TreeNodeTextField {
    fn visualize(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TreeNodeTextField::Feature(feature) => {
                return write!(f, "feature: {}", feature);
            }
            TreeNodeTextField::Partition(partition) => {
                return write!(f, "partition: {}", partition);
            }
            TreeNodeTextField::Class(class) => {
                return write!(f, "class: {:?}", class);
            }
            TreeNodeTextField::Prediction(prediction) => {
                return write!(f, "prediction: {}", prediction);
            }
            TreeNodeTextField::Loss(loss) => {
                return write!(f, "loss: {}", loss);
            }
        }
    }

    fn emphasize(&self) -> bool {
        false
    }
}

pub fn laplace_smoothing(ni: usize, n: usize, a: f32, k: usize) -> f32 {
    (ni as f32 + a) / (n as f32 + a * k as f32)
}

pub fn vec_aver(v: &Vec<f32>) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}

pub fn rand_sub_rep<'a>(dataset: &'a Vec<Vec<f32>>, new_dataset: &mut Vec<&'a Vec<f32>>) {
    let mut rng = rand::rng();
    if new_dataset.len() != 0 {
        for i in 0..dataset.len() {
            new_dataset[i] = &dataset[rng.random_range(0..dataset.len())];
        }
    } else {
        for _ in dataset {
            new_dataset.push(&dataset[rng.random_range(0..dataset.len())]);
        }
    }
}

pub fn max_freq_distribution_class(class_distribution: &HashMap<OrderedFloat<f32>, usize>) -> f32 {
    **class_distribution
        .iter()
        .max_by_key(|entry| entry.1)
        .unwrap()
        .0
}

pub fn max_freq_class(v: &Vec<f32>) -> f32 {
    let mut class_distribution: HashMap<OrderedFloat<f32>, usize> = Default::default();
    for element in v {
        class_distribution_update(&mut class_distribution, *element);
    }
    max_freq_distribution_class(&class_distribution)
}

pub fn dataset_y_aver(dataset: &Vec<Vec<f32>>) -> f32 {
    let mut sum_y: f32 = 0.;
    for row in dataset {
        sum_y += row.last().unwrap();
    }
    return sum_y / dataset.len() as f32;
}

pub fn draw_point_graphs(
    path: &str,
    caption: &str,
    graphs: Vec<Vec<(f32, f32)>>,
    colors: Vec<RGBColor>,
    labels: Vec<&str>,
    x_spec: std::ops::Range<f32>,
    y_spec: std::ops::Range<f32>,
    resolution: (u32, u32),
    x_desc: &str,
    y_desc: &str
) {
    let font_type = "sans-serif";
    let root = BitMapBackend::new(path, resolution).into_drawing_area();
    root.fill(&WHITE);
    let root = root.margin(10, 10, 10, 10);
    // After this point, we should be able to construct a chart context
    let mut chart = ChartBuilder::on(&root)
        // Set the caption of the chart
        .caption(caption, (font_type, 40).into_font())
        // Set the size of the label region
        .x_label_area_size(35)
        .y_label_area_size(60)
        // Finally attach a coordinate on the drawing area and make a chart context
        .build_cartesian_2d(x_spec, y_spec)
        .unwrap();

    // Then we can draw a mesh
    chart
        .configure_mesh()
        // We can customize the maximum number of labels allowed for each axis
        .x_labels(5)
        .y_labels(5)
        .x_label_style((font_type, 20).into_font())
        .y_label_style((font_type, 20).into_font())
        .x_desc(x_desc)
        .y_desc(y_desc)
        // We can also change the format of the label text
        .y_label_formatter(&|x| format!("{:.2}", x))
        .draw()
        .unwrap();

    for index in 0..graphs.len() {
        let graph = &graphs[index];
        let color = &colors[index];
        let label = labels[index];
        chart
            .draw_series(LineSeries::new(graph.clone(), color))
            .unwrap()
            .label(label)
            .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &color));
        // Similarly, we can draw point series
        chart
            .draw_series(PointSeries::of_element(
                graph.clone(),
                5,
                color,
                &|c, s, st| {
                    return EmptyElement::at(c)    // We want to construct a composed element on-the-fly
            + Circle::new((0,0),s,st.filled()) // At this point, the new pixel coordinate is established
            //+ Text::new(format!("{:?}", c), (10, 0), (font_type, 13).into_font());
                },
            ))
            .unwrap();
    }
    chart
        .configure_series_labels()
        .label_font((font_type, 20).into_font())
        .background_style(&WHITE.mix(0.8))
        .border_style(&BLACK)
        .draw()
        .unwrap();
    root.present().unwrap();
}

pub fn load_titanic_dataset() -> Vec<Vec<f32>>{
    let mut rdr = csv::Reader::from_path("datasets/Titanic-Dataset.csv").unwrap();
    let mut dataset: Vec<Vec<f32>> = vec![];
    for result in rdr.records() {
        let record = result.unwrap();
        let mut row: Vec<f32> = vec![
        record[2].parse().unwrap(),
        match  &record[4] {
            "male" => 1.,
            "female" => 2.,
            _=> 0.
        },
        record[5].parse().unwrap_or(0.),
        record[6].parse().unwrap(),
        record[7].parse().unwrap(),
        record[9].parse().unwrap(), 
        record[1].parse().unwrap()];
        dataset.push(row);
    }
    let mut rng = rng();
    dataset.shuffle(&mut rng);
    return dataset;
}

pub fn load_california_dataset() -> Vec<Vec<f32>>{
    let mut rdr = csv::Reader::from_path("datasets/housing.csv").unwrap();
    let mut dataset: Vec<Vec<f32>> = vec![];
    for result in rdr.records() {
        let record = result.unwrap();
        //println!("{:?}", record);
        let mut row: Vec<f32> = vec![
        record[0].parse().unwrap(),
        record[1].parse().unwrap_or(0.),
        record[2].parse().unwrap(),
        record[3].parse().unwrap(),
        record[4].parse().unwrap_or(0.), 
        record[5].parse().unwrap(),
        record[6].parse().unwrap(),
        record[7].parse().unwrap(),
        record[8].parse().unwrap()];
        dataset.push(row);
    }
    let mut rng = rng();
    dataset.shuffle(&mut rng);
    return dataset;
}

pub fn load_boston_dataset() -> Vec<Vec<f32>>{
    let mut rdr = csv::Reader::from_path("datasets/HousingData.csv").unwrap();
    let mut dataset: Vec<Vec<f32>> = vec![];
    for result in rdr.records() {
        let record = result.unwrap();
        //println!("{:?}", record);
        let mut row: Vec<f32> = vec![];
        for element in &record{
            row.push(element.parse().unwrap_or(-1.));
        }
        dataset.push(row);
    }
    let mut rng = rng();
    dataset.shuffle(&mut rng);
    return dataset;
}
