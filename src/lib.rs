//! Local Tessera-small text-to-pixel-emoji inference.
//!
//! The official distribution is exported as ONNX. The fetch step rewrites the
//! pinned graphs into a Candle-compatible cache in Rust; the native evaluator
//! then loads those converted graphs. Rust also owns tokenization, sampling,
//! image creation, the CLI, and the HTTP service.

#[cfg(feature = "cuda")]
mod attention;
pub mod download;

use std::{
    path::{Path, PathBuf},
    sync::Mutex,
};

use anyhow::{Context, Result, bail};
#[cfg(feature = "cuda")]
use candle_core::{CpuStorage, CudaStorage, CustomOp1, CustomOp2, CustomOp3, DType, Layout, Shape};
use candle_core::{Device, Tensor};
use candle_onnx::onnx::{ModelProto, TensorProto, tensor_proto::DataType};
#[cfg(not(feature = "cuda"))]
use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat, RgbaImage};
use prost::Message;
use serde::Deserialize;
use std::collections::HashMap;
use tokenizers::Tokenizer;

const GRID: usize = 16;
const PIXELS: usize = GRID * GRID;
const PALETTE_SIZE: usize = 512;
const MASK: i64 = 512;
const TEXT_LEN: usize = 24;
const TEXT_DIM: usize = 512;
const CHOICE_TEMPERATURE: f64 = 2.0;
const NMS_THRESHOLD: f64 = 0.9;
const MAX_PROMPT_CHARS: usize = 1_000;

pub fn cache_root() -> PathBuf {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
        .unwrap_or_else(|| PathBuf::from(".cache"))
}

pub fn default_models_dir() -> PathBuf {
    cache_root()
        .join("slackmoji-rs/models")
        .join(download::MODEL_REVISION)
}

#[derive(Clone, Debug)]
pub struct Config {
    pub model_dir: PathBuf,
    pub device: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_dir: default_models_dir(),
            device: if cfg!(feature = "cuda") {
                "auto"
            } else {
                "cpu"
            }
            .into(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct GenerateOptions {
    pub count: usize,
    pub seed: u32,
    pub steps: usize,
    pub guidance: f32,
    pub size: u32,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            count: 4,
            seed: 0,
            steps: 16,
            guidance: 3.0,
            size: 128,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Sprite {
    /// Palette token per pixel, row-major, 16x16. Token 0 is transparent.
    pub tokens: Vec<u16>,
    /// RGBA pixels expanded to `size x size` with nearest-neighbor scaling.
    pub rgba: Vec<u8>,
    pub size: u32,
}

#[derive(Deserialize)]
struct PaletteFile {
    palette_rgba: Vec<[u8; 4]>,
}

#[derive(Deserialize)]
struct SelfTestFile {
    ids: Vec<i64>,
    argmax: Vec<usize>,
    top: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct SelfTestResult {
    pub matching_argmax: usize,
    pub total: usize,
    pub mean_top_logit_error: f64,
}

struct CandleGraph {
    proto: candle_onnx::onnx::ModelProto,
    initializers: HashMap<String, Tensor>,
    shape_cache_names: Vec<String>,
    shape_output_cache: Mutex<HashMap<ShapeCacheKey, HashMap<String, Tensor>>>,
    shape_cache_enabled: bool,
}

type ShapeCacheKey = Vec<(String, Vec<usize>)>;

const SHAPE_OUTPUT_CACHE_MAX_KEYS: usize = 8;

fn shape_cache_key(inputs: &HashMap<String, Tensor>) -> ShapeCacheKey {
    let mut key = inputs
        .iter()
        .map(|(name, value)| (name.clone(), value.dims().to_vec()))
        .collect::<Vec<_>>();
    key.sort_by(|left, right| left.0.cmp(&right.0));
    key
}

fn shape_output_cache_enabled() -> bool {
    std::env::var("SLACKMOJI_SHAPE_OUTPUT_CACHE")
        .map(|value| matches!(value.as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

impl CandleGraph {
    fn load(path: &Path, device: &Device) -> Result<Self> {
        let mut proto = candle_onnx::read_file(path)
            .with_context(|| format!("reading ONNX model {}", path.display()))?;
        rewrite_rmsnorm(&mut proto)?;
        rewrite_rmsnorm_core(&mut proto)?;
        rewrite_silu(&mut proto)?;
        let graph = proto.graph.as_mut().context("ONNX model has no graph")?;
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            attention::fuse_softmax_casts(graph);
        }
        let (metadata_values, _data_types, host_shape_values) = shape_metadata_values(graph);
        let shape_cache_enabled = shape_output_cache_enabled();
        let shape_cache_names = if shape_cache_enabled {
            let cacheable_values = shape_cacheable_values(graph);
            let mut names = host_shape_values
                .intersection(&cacheable_values)
                .cloned()
                .into_iter()
                .collect::<Vec<_>>();
            names.sort();
            let existing_outputs = graph
                .output
                .iter()
                .map(|output| output.name.clone())
                .collect::<std::collections::HashSet<_>>();
            for name in &names {
                if !existing_outputs.contains(name) {
                    graph.output.push(candle_onnx::onnx::ValueInfoProto {
                        name: name.clone(),
                        ..Default::default()
                    });
                }
            }
            names
        } else {
            Vec::new()
        };
        for node in &mut graph.node {
            let metadata_output = node
                .output
                .iter()
                .filter(|output| !output.is_empty())
                .all(|output| metadata_values.contains(output));
            if metadata_output && node.op_type != "Shape" && node.op_type != "Size" {
                node.attribute.push(candle_onnx::onnx::AttributeProto {
                    name: "slackmoji_metadata_node".into(),
                    r#type: candle_onnx::onnx::attribute_proto::AttributeType::Int as i32,
                    i: 1,
                    ..Default::default()
                });
            }
            if node.op_type == "ConstantOfShape" && metadata_output {
                node.attribute.push(candle_onnx::onnx::AttributeProto {
                    name: "slackmoji_metadata_output".into(),
                    r#type: candle_onnx::onnx::attribute_proto::AttributeType::Int as i32,
                    i: 1,
                    ..Default::default()
                });
            }
            let host_shape_output = node
                .output
                .iter()
                .filter(|output| !output.is_empty())
                .all(|output| host_shape_values.contains(output));
            if host_shape_output && node.op_type != "Shape" && node.op_type != "Size" {
                node.attribute.push(candle_onnx::onnx::AttributeProto {
                    name: "slackmoji_host_shape_node".into(),
                    r#type: candle_onnx::onnx::attribute_proto::AttributeType::Int as i32,
                    i: 1,
                    ..Default::default()
                });
            }
            if !host_shape_output
                && node
                    .input
                    .iter()
                    .any(|input| host_shape_values.contains(input))
            {
                node.attribute.push(candle_onnx::onnx::AttributeProto {
                    name: "slackmoji_align_host_scalars".into(),
                    r#type: candle_onnx::onnx::attribute_proto::AttributeType::Int as i32,
                    i: 1,
                    ..Default::default()
                });
            }
        }
        let consumed: std::collections::HashSet<String> = graph
            .node
            .iter()
            .flat_map(|node| node.input.iter().filter(|name| !name.is_empty()).cloned())
            .collect();
        let initializers = std::mem::take(&mut graph.initializer);
        let mut tensors = HashMap::with_capacity(initializers.len());
        let cpu = Device::Cpu;
        for initializer in initializers
            .into_iter()
            .filter(|init| consumed.contains(&init.name))
        {
            let metadata_dtype = matches!(
                DataType::try_from(initializer.data_type).ok(),
                Some(
                    DataType::Int8
                        | DataType::Int16
                        | DataType::Int32
                        | DataType::Int64
                        | DataType::Uint8
                        | DataType::Uint32
                        | DataType::Bool
                )
            );
            let target = if metadata_values.contains(&initializer.name) && metadata_dtype {
                &cpu
            } else {
                device
            };
            let tensor = candle_onnx::eval::get_tensor(&initializer, &initializer.name)
                .with_context(|| {
                    format!("converting ONNX initializer {} to Candle", initializer.name)
                })?
                .to_device(target)
                .with_context(|| {
                    format!("placing initializer {} on {:?}", initializer.name, target)
                })?;
            tensors.insert(initializer.name, tensor);
        }
        if device.is_cuda() {
            prepare_cuda_weights(graph, &mut tensors)?;
        }
        Ok(Self {
            proto,
            initializers: tensors,
            shape_cache_names,
            shape_output_cache: Mutex::new(HashMap::new()),
            shape_cache_enabled,
        })
    }

    fn run(&self, inputs: HashMap<String, Tensor>) -> Result<HashMap<String, Tensor>> {
        let shape_key = self.shape_cache_enabled.then(|| shape_cache_key(&inputs));
        let mut values = self.initializers.clone();
        values.extend(inputs);
        let cached_shape_values = if let Some(shape_key) = &shape_key {
            self.shape_output_cache
                .lock()
                .map_err(|_| anyhow::anyhow!("shape output cache lock poisoned"))?
                .get(shape_key)
                .cloned()
                .unwrap_or_default()
        } else {
            HashMap::new()
        };
        values.extend(cached_shape_values);
        #[cfg(feature = "cuda")]
        let result: anyhow::Result<HashMap<String, Tensor>> = {
            candle_onnx::simple_eval_with_fused_ops_and_gather(
                &self.proto,
                values,
                Some(&CudaDepthwiseConv2d),
                Some(&CudaRmsNorm),
                Some(&CudaSilu),
                Some(&CudaClipGather),
            )
            .map_err(anyhow::Error::from)
        };
        #[cfg(not(feature = "cuda"))]
        let result: anyhow::Result<HashMap<String, Tensor>> =
            { candle_onnx::simple_eval(&self.proto, values).map_err(anyhow::Error::from) };

        let outputs: HashMap<String, Tensor> = result?;
        if let Some(shape_key) = shape_key.filter(|_| !self.shape_cache_names.is_empty()) {
            let mut shape_values = HashMap::new();
            for name in &self.shape_cache_names {
                if let Some(value) = outputs.get(name) {
                    shape_values.insert(name.clone(), value.clone());
                }
            }
            if !shape_values.is_empty() {
                let mut cache = self
                    .shape_output_cache
                    .lock()
                    .map_err(|_| anyhow::anyhow!("shape output cache lock poisoned"))?;
                if cache.contains_key(&shape_key) {
                    cache.insert(shape_key, shape_values);
                } else if cache.len() < SHAPE_OUTPUT_CACHE_MAX_KEYS {
                    cache.insert(shape_key, shape_values);
                }
            }
        }
        Ok(outputs)
    }
}

/// Materialize invariant weight layouts and precision once on the selected
/// device. This also works with already downloaded mixed precision graphs.
fn prepare_cuda_weights(
    graph: &mut candle_onnx::onnx::GraphProto,
    tensors: &mut HashMap<String, Tensor>,
) -> Result<()> {
    let mut runtime_nodes = Vec::with_capacity(graph.node.len());
    for node in std::mem::take(&mut graph.node) {
        let value = match (node.input.as_slice(), node.output.as_slice()) {
            ([input], [output]) => tensors
                .get(input)
                .filter(|weight| weight.device().is_cuda() && weight.rank() >= 2)
                .and_then(|weight| match node.op_type.as_str() {
                    "Cast" => {
                        let dtype = node.attribute.iter().find(|attr| attr.name == "to")?;
                        if dtype.i != DataType::Float16 as i64 {
                            return None;
                        }
                        Some(weight.to_dtype(candle_core::DType::F16))
                    }
                    "Transpose" => Some(
                        match node.attribute.iter().find(|attr| attr.name == "perm") {
                            Some(perm) => {
                                let axes = perm
                                    .ints
                                    .iter()
                                    .map(|&axis| axis as usize)
                                    .collect::<Vec<_>>();
                                weight.permute(axes).and_then(|weight| weight.contiguous())
                            }
                            None => weight.t().and_then(|weight| weight.contiguous()),
                        },
                    ),
                    _ => None,
                })
                .map(|value| value.map(|weight| (output.clone(), weight)))
                .transpose()
                .with_context(|| format!("preparing CUDA weight for {}", node.name))?,
            _ => None,
        };
        if let Some((name, weight)) = value {
            tensors.insert(name, weight);
        } else {
            runtime_nodes.push(node);
        }
    }
    graph.node = runtime_nodes;
    let used_names: std::collections::HashSet<_> = graph
        .node
        .iter()
        .flat_map(|node| node.input.iter().map(String::as_str))
        .chain(graph.output.iter().map(|output| output.name.as_str()))
        .collect();
    tensors.retain(|name, _| used_names.contains(name.as_str()));
    Ok(())
}

/// Return values that only participate in ONNX shape/control calculations.
/// Their initializers can stay on CPU, which avoids copying tiny shape tensors
/// back from CUDA every time the interpreted graph is evaluated.
fn shape_metadata_values(
    graph: &candle_onnx::onnx::GraphProto,
) -> (
    std::collections::HashSet<String>,
    HashMap<String, DataType>,
    std::collections::HashSet<String>,
) {
    use std::collections::{HashMap, HashSet};

    fn is_metadata_dtype(dtype: Option<DataType>) -> bool {
        matches!(
            dtype,
            Some(
                DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Int64
                    | DataType::Uint8
                    | DataType::Uint32
                    | DataType::Bool
            )
        )
    }

    fn metadata_inputs(node: &candle_onnx::onnx::NodeProto) -> Vec<usize> {
        match node.op_type.as_str() {
            "Reshape" | "Expand" | "Squeeze" | "Unsqueeze" | "Split" | "Tile" | "Pad" => {
                vec![1]
            }
            "ConstantOfShape" => vec![0],
            "Slice" => (1..node.input.len()).collect(),
            "ReduceMean" | "ReduceSum" | "ReduceMin" | "ReduceMax" => vec![1],
            "Gather" => vec![1],
            "CumSum" => vec![1],
            "Resize" => vec![2, 3],
            "Range" => vec![0, 1, 2],
            "OneHot" => vec![1, 2],
            _ => Vec::new(),
        }
    }

    fn is_shape_producer(op_type: &str) -> bool {
        matches!(
            op_type,
            "Shape"
                | "Size"
                | "Gather"
                | "Concat"
                | "Cast"
                | "Slice"
                | "Squeeze"
                | "Unsqueeze"
                | "Add"
                | "Sub"
                | "Mul"
                | "Div"
                | "Min"
                | "Max"
                | "Where"
                | "Equal"
                | "Less"
                | "Greater"
                | "LessOrEqual"
                | "GreaterOrEqual"
                | "Range"
                | "Reshape"
                | "Expand"
                | "ConstantOfShape"
        )
    }

    let mut data_types = HashMap::<String, DataType>::new();
    for initializer in &graph.initializer {
        if let Ok(data_type) = DataType::try_from(initializer.data_type) {
            data_types.insert(initializer.name.clone(), data_type);
        }
    }
    for input in &graph.input {
        let tensor_type = input
            .r#type
            .as_ref()
            .and_then(|input_type| input_type.value.as_ref())
            .and_then(|value| match value {
                candle_onnx::onnx::type_proto::Value::TensorType(tensor_type) => Some(tensor_type),
                _ => None,
            });
        if let Some(data_type) =
            tensor_type.and_then(|tensor_type| DataType::try_from(tensor_type.elem_type).ok())
        {
            data_types.insert(input.name.clone(), data_type);
        }
    }
    for value_info in graph.value_info.iter().chain(graph.output.iter()) {
        let tensor_type = value_info
            .r#type
            .as_ref()
            .and_then(|value_type| value_type.value.as_ref())
            .and_then(|value| match value {
                candle_onnx::onnx::type_proto::Value::TensorType(tensor_type) => Some(tensor_type),
                _ => None,
            });
        if let Some(data_type) =
            tensor_type.and_then(|tensor_type| DataType::try_from(tensor_type.elem_type).ok())
        {
            data_types.insert(value_info.name.clone(), data_type);
        }
    }
    for node in &graph.node {
        let input_type = |index: usize| -> Option<DataType> {
            node.input
                .get(index)
                .and_then(|name| data_types.get(name))
                .copied()
        };
        let all_inputs_same_type = || -> Option<DataType> {
            let mut types = node
                .input
                .iter()
                .filter(|name| !name.is_empty())
                .map(|name| data_types.get(name).copied());
            let first = types.next()??;
            types.all(|dtype| dtype == Some(first)).then_some(first)
        };
        let output_type = match node.op_type.as_str() {
            "Shape" | "Size" | "NonZero" => Some(DataType::Int64),
            "Equal" | "Less" | "Greater" | "LessOrEqual" | "GreaterOrEqual" => {
                all_inputs_same_type().map(|_| DataType::Bool)
            }
            "Cast" => node
                .attribute
                .iter()
                .find(|attribute| attribute.name == "to")
                .and_then(|attribute| DataType::try_from(attribute.i as i32).ok()),
            "Where" => {
                let yes = input_type(1);
                let no = input_type(2);
                (yes.is_some() && yes == no).then_some(yes.unwrap())
            }
            "OneHot" => input_type(2),
            "Gather" | "Slice" | "Squeeze" | "Unsqueeze" | "Reshape" | "Expand" => input_type(0),
            "Concat" | "Add" | "Sub" | "Mul" | "Div" | "Min" | "Max" | "Range" => {
                all_inputs_same_type()
            }
            "ReduceMean" | "ReduceSum" | "ReduceMin" | "ReduceMax" | "CumSum" => input_type(0),
            "ConstantOfShape" => node
                .attribute
                .iter()
                .find(|attribute| attribute.name == "value")
                .and_then(|attribute| attribute.t.as_ref())
                .and_then(|tensor| DataType::try_from(tensor.data_type).ok())
                .or(Some(DataType::Float)),
            _ => None,
        };
        if let Some(output_type) = output_type {
            for output in &node.output {
                if !output.is_empty() {
                    data_types.insert(output.clone(), output_type);
                }
            }
        }
    }

    let mut producers = HashMap::<&str, usize>::new();
    let mut consumers = HashMap::<&str, Vec<(usize, usize)>>::new();
    for (node_index, node) in graph.node.iter().enumerate() {
        for output in &node.output {
            producers.insert(output, node_index);
        }
        for (input_index, input) in node.input.iter().enumerate() {
            if !input.is_empty() {
                consumers
                    .entry(input)
                    .or_default()
                    .push((node_index, input_index));
            }
        }
    }

    // Track values derived solely from Shape/Size and shape-control constants.
    // This includes floating scalars such as Cast(shape) -> Sqrt; they stay on
    // CPU, then are copied to the model device only at a consuming model op.
    let initializer_names = graph
        .initializer
        .iter()
        .map(|initializer| initializer.name.as_str())
        .collect::<HashSet<_>>();
    let mut host_shape_values = HashSet::<String>::new();
    for node in &graph.node {
        let input_is_shape_or_static = |index: usize| {
            node.input.get(index).is_some_and(|input| {
                host_shape_values.contains(input) || initializer_names.contains(input.as_str())
            })
        };
        let first_input_is_shape = || {
            node.input
                .first()
                .is_some_and(|input| host_shape_values.contains(input))
        };
        let has_shape_input = || {
            node.input
                .iter()
                .any(|input| host_shape_values.contains(input))
        };
        let all_inputs_shape_or_static = || {
            node.input
                .iter()
                .enumerate()
                .filter(|(_, input)| !input.is_empty())
                .all(|(index, _)| input_is_shape_or_static(index))
        };
        let derived = match node.op_type.as_str() {
            "Shape" | "Size" => true,
            "Gather" | "Slice" => input_is_shape_or_static(0) && first_input_is_shape(),
            "Cast" | "Sqrt" | "Neg" | "Reciprocal" | "Squeeze" => first_input_is_shape(),
            "Add" | "Sub" | "Mul" | "Div" | "Pow" => {
                has_shape_input() && all_inputs_shape_or_static()
            }
            "Range" => has_shape_input() && all_inputs_shape_or_static(),
            _ => false,
        };
        if derived {
            host_shape_values.extend(
                node.output
                    .iter()
                    .filter(|output| !output.is_empty())
                    .cloned(),
            );
        }
    }

    let mut metadata_uses = HashSet::<(usize, usize)>::new();
    let mut pending = Vec::<String>::new();
    let mut visited_producers = HashSet::<usize>::new();
    let mut metadata_names = HashSet::<String>::new();
    for (node_index, node) in graph.node.iter().enumerate() {
        for input_index in metadata_inputs(node) {
            if let Some(name) = node.input.get(input_index).filter(|name| !name.is_empty()) {
                if !is_metadata_dtype(data_types.get(name).copied()) {
                    continue;
                }
                metadata_uses.insert((node_index, input_index));
                metadata_names.insert(name.clone());
                pending.push(name.clone());
            }
        }
    }
    while let Some(name) = pending.pop() {
        let Some(&producer_index) = producers.get(name.as_str()) else {
            continue;
        };
        let producer = &graph.node[producer_index];
        if !is_shape_producer(&producer.op_type) || !visited_producers.insert(producer_index) {
            continue;
        }
        if producer.op_type == "Shape" || producer.op_type == "Size" {
            continue;
        }
        for (input_index, input) in producer.input.iter().enumerate() {
            if input.is_empty() {
                continue;
            }
            if !is_metadata_dtype(data_types.get(input).copied()) {
                continue;
            }
            metadata_uses.insert((producer_index, input_index));
            metadata_names.insert(input.clone());
            pending.push(input.clone());
        }
    }

    metadata_names.retain(|name| {
        if !is_metadata_dtype(data_types.get(name).copied()) {
            return false;
        }
        if graph.output.iter().any(|output| output.name == *name) {
            return false;
        }
        consumers.get(name.as_str()).is_some_and(|uses| {
            !uses.is_empty() && uses.iter().all(|use_| metadata_uses.contains(use_))
        })
    });
    (metadata_names, data_types, host_shape_values)
}

/// Values safe to reuse across inference passes with identical input shapes.
/// Only shape operators and operations whose parameters are static or already
/// shape-derived are admitted; data-dependent Gather indices remain live.
fn shape_cacheable_values(
    graph: &candle_onnx::onnx::GraphProto,
) -> std::collections::HashSet<String> {
    use std::collections::HashSet;

    let initializer_names = graph
        .initializer
        .iter()
        .map(|initializer| initializer.name.as_str())
        .collect::<HashSet<_>>();
    let graph_input_names = graph
        .input
        .iter()
        .map(|input| input.name.as_str())
        .collect::<HashSet<_>>();
    let mut cacheable = HashSet::<String>::new();
    let mut producers = HashMap::<&str, &candle_onnx::onnx::NodeProto>::new();

    for node in &graph.node {
        let input_is_static_or_cacheable = |index: usize| {
            node.input.get(index).is_some_and(|input| {
                input.is_empty()
                    || cacheable.contains(input)
                    || initializer_names.contains(input.as_str())
            })
        };
        let all_inputs_static_or_cacheable = || {
            node.input
                .iter()
                .enumerate()
                .filter(|(_, input)| !input.is_empty())
                .all(|(index, _)| input_is_static_or_cacheable(index))
        };
        let first_input_cacheable = || {
            node.input
                .first()
                .is_some_and(|input| cacheable.contains(input))
        };
        let has_cacheable_input = || node.input.iter().any(|input| cacheable.contains(input));
        let derived = match node.op_type.as_str() {
            "Shape" | "Size" => node.input.first().is_some_and(|input| {
                graph_input_names.contains(input.as_str())
                    || initializer_names.contains(input.as_str())
                    || cacheable.contains(input)
            }),
            "Cast" | "Sqrt" | "Neg" | "Reciprocal" | "Squeeze" => {
                first_input_cacheable() && all_inputs_static_or_cacheable()
            }
            "Gather" | "Slice" | "Reshape" => {
                first_input_cacheable() && all_inputs_static_or_cacheable()
            }
            "Add" | "Sub" | "Mul" | "Div" | "Pow" => {
                has_cacheable_input() && all_inputs_static_or_cacheable()
            }
            "Range" => all_inputs_static_or_cacheable(),
            _ => false,
        };
        if derived {
            for output in node.output.iter().filter(|output| !output.is_empty()) {
                cacheable.insert(output.clone());
                producers.insert(output, node);
            }
        }
    }

    let cacheable_outputs = cacheable.clone();
    cacheable.retain(|name| {
        producers.get(name.as_str()).is_some_and(|producer| {
            producer
                .output
                .iter()
                .filter(|output| !output.is_empty())
                .all(|output| cacheable_outputs.contains(output))
        })
    });
    cacheable
}

/// Collapse the exported RMSNorm decomposition into one project op. The
/// source graph spells this as x*x -> ReduceMean -> epsilon -> sqrt -> rsqrt
/// -> x*rsqrt -> scale, which otherwise launches many small CUDA kernels.
fn rewrite_rmsnorm(proto: &mut ModelProto) -> Result<usize> {
    use candle_onnx::onnx::{AttributeProto, attribute_proto::AttributeType};

    let graph = proto.graph.as_mut().context("ONNX model has no graph")?;
    let initializers: HashMap<String, TensorProto> = graph
        .initializer
        .iter()
        .cloned()
        .map(|tensor| (tensor.name.clone(), tensor))
        .collect();
    let mut producer = HashMap::<String, usize>::new();
    let mut consumers = HashMap::<String, Vec<usize>>::new();
    for (index, node) in graph.node.iter().enumerate() {
        for output in &node.output {
            producer.insert(output.clone(), index);
        }
        for input in node.input.iter().filter(|name| !name.is_empty()) {
            consumers.entry(input.clone()).or_default().push(index);
        }
    }
    let scalar_f32 = |name: &str| -> Result<Option<f32>> {
        let Some(proto) = initializers.get(name) else {
            return Ok(None);
        };
        if DataType::try_from(proto.data_type).ok() != Some(DataType::Float) {
            return Ok(None);
        }
        let tensor = candle_onnx::eval::get_tensor(proto, name)?;
        let values = tensor.flatten_all()?.to_vec1::<f32>()?;
        Ok((values.len() == 1).then_some(values[0]))
    };
    let only_consumer = |value: &str| -> Option<usize> {
        let uses = consumers.get(value)?;
        (uses.len() == 1).then_some(uses[0])
    };
    let node_output = |index: usize| -> Option<&str> {
        graph.node.get(index)?.output.first().map(String::as_str)
    };
    let node_input = |index: usize, pos: usize| -> Option<&str> {
        graph.node.get(index)?.input.get(pos).map(String::as_str)
    };

    let mut replacement_at = HashMap::<usize, candle_onnx::onnx::NodeProto>::new();
    let mut removed = std::collections::HashSet::<usize>::new();
    for (reduce_index, reduce) in graph.node.iter().enumerate() {
        if reduce.op_type != "ReduceMean"
            || reduce.input.len() != 1
            || reduce.output.len() != 1
            || reduce
                .attribute
                .iter()
                .find(|attribute| attribute.name == "keepdims")
                .is_some_and(|attribute| attribute.i != 1)
            || !reduce
                .attribute
                .iter()
                .find(|attribute| attribute.name == "axes")
                .is_some_and(|attribute| attribute.ints.as_slice() == [-1])
        {
            continue;
        }
        let Some(&square_index) = producer.get(&reduce.input[0]) else {
            continue;
        };
        let square = &graph.node[square_index];
        if square.op_type != "Mul"
            || square.input.len() != 2
            || square.input[0] != square.input[1]
            || node_output(square_index) != Some(reduce.input[0].as_str())
        {
            continue;
        }
        let x = square.input[0].as_str();
        let Some(add_index) = only_consumer(&reduce.output[0]) else {
            continue;
        };
        let add = &graph.node[add_index];
        if add.op_type != "Add" || add.input.len() != 2 {
            continue;
        }
        let epsilon_name = if add.input[0] == reduce.output[0] {
            add.input[1].as_str()
        } else if add.input[1] == reduce.output[0] {
            add.input[0].as_str()
        } else {
            continue;
        };
        let Some(epsilon) = scalar_f32(epsilon_name)? else {
            continue;
        };
        let Some(sqrt_index) = node_output(add_index).and_then(only_consumer) else {
            continue;
        };
        let sqrt = &graph.node[sqrt_index];
        if sqrt.op_type != "Sqrt" || node_input(sqrt_index, 0) != node_output(add_index) {
            continue;
        }
        let Some(div_index) = node_output(sqrt_index).and_then(only_consumer) else {
            continue;
        };
        let div = &graph.node[div_index];
        if div.op_type != "Div" || div.input.len() != 2 {
            continue;
        }
        let numerator_name = if div.input[1] == node_output(sqrt_index).unwrap_or_default() {
            div.input[0].as_str()
        } else if div.input[0] == node_output(sqrt_index).unwrap_or_default() {
            div.input[1].as_str()
        } else {
            continue;
        };
        let Some(numerator) = scalar_f32(numerator_name)? else {
            continue;
        };
        let Some(mul_index) = node_output(div_index).and_then(only_consumer) else {
            continue;
        };
        let mul = &graph.node[mul_index];
        if mul.op_type != "Mul" || mul.input.len() != 2 {
            continue;
        }
        let input_x = if mul.input[0] == x
            && mul.input[1] == node_output(div_index).unwrap_or_default()
        {
            mul.input[0].as_str()
        } else if mul.input[1] == x && mul.input[0] == node_output(div_index).unwrap_or_default() {
            mul.input[1].as_str()
        } else {
            continue;
        };
        if input_x != x {
            continue;
        }
        let Some(scale_index) = node_output(mul_index).and_then(only_consumer) else {
            continue;
        };
        let scale_mul = &graph.node[scale_index];
        if scale_mul.op_type != "Mul" || scale_mul.input.len() != 2 {
            continue;
        }
        let scale_name = if scale_mul.input[0] == node_output(mul_index).unwrap_or_default() {
            scale_mul.input[1].as_str()
        } else if scale_mul.input[1] == node_output(mul_index).unwrap_or_default() {
            scale_mul.input[0].as_str()
        } else {
            continue;
        };
        if scale_name.is_empty() || scale_mul.output.len() != 1 {
            continue;
        }
        let output = scale_mul.output[0].clone();
        replacement_at.insert(
            scale_index,
            candle_onnx::onnx::NodeProto {
                input: vec![x.to_owned(), scale_name.to_owned()],
                output: vec![output],
                name: format!("{}/slackmoji_rms_norm", scale_mul.name),
                op_type: "SlackMojiRmsNorm".into(),
                attribute: vec![
                    AttributeProto {
                        name: "epsilon".into(),
                        r#type: AttributeType::Float as i32,
                        f: epsilon,
                        ..Default::default()
                    },
                    AttributeProto {
                        name: "numerator".into(),
                        r#type: AttributeType::Float as i32,
                        f: numerator,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
        );
        removed.extend([
            square_index,
            reduce_index,
            add_index,
            sqrt_index,
            div_index,
            mul_index,
        ]);
    }
    if replacement_at.is_empty() {
        return Ok(0);
    }
    let fused = replacement_at.len();
    let mut rewritten = Vec::with_capacity(graph.node.len() - removed.len());
    for (index, node) in graph.node.drain(..).enumerate() {
        if removed.contains(&index) {
            continue;
        }
        rewritten.push(replacement_at.remove(&index).unwrap_or(node));
    }
    graph.node = rewritten;
    Ok(fused)
}

/// Convert source ONNX into the Candle-loadable graph cache during `fetch`.
pub(crate) fn prepare_candle_model(source: &Path, destination: &Path) -> Result<()> {
    let mut proto = candle_onnx::read_file(source)
        .with_context(|| format!("reading source model {}", source.display()))?;
    convert_int8_weights(&mut proto)?;
    fold_constant_nodes(&mut proto)?;
    rewrite_sigmoid(&mut proto)?;
    rewrite_gemm(&mut proto)?;
    rewrite_constant_of_shape(&mut proto)?;
    std::fs::write(destination, proto.encode_to_vec())
        .with_context(|| format!("writing converted model {}", destination.display()))
}

/// Candle has no signed 8-bit tensor storage. The public Tessera export uses
/// symmetric int8 weights followed by `DequantizeLinear`, so fold those static
/// weight conversions into float initializers during the cache conversion.
fn convert_int8_weights(proto: &mut ModelProto) -> Result<()> {
    let graph = proto.graph.as_mut().context("ONNX model has no graph")?;
    let source: HashMap<String, TensorProto> = graph
        .initializer
        .iter()
        .cloned()
        .map(|tensor| (tensor.name.clone(), tensor))
        .collect();
    let mut constant_axes = HashMap::<String, Vec<i64>>::new();
    for node in &graph.node {
        if node.op_type != "Constant" || node.output.is_empty() {
            continue;
        }
        if let Some(value) = node
            .attribute
            .iter()
            .find(|attribute| attribute.name == "value")
            .and_then(|attribute| attribute.t.as_ref())
        {
            if DataType::try_from(value.data_type).ok() == Some(DataType::Int64) {
                constant_axes.insert(node.output[0].clone(), tensor_i64_values(value)?);
            }
        }
    }
    let mut replacement_nodes = Vec::with_capacity(graph.node.len());
    let mut replacement_weights = Vec::new();

    for node in &graph.node {
        if node.op_type == "ReduceMean" && node.input.len() > 1 && !node.input[1].is_empty() {
            let axes = source
                .get(&node.input[1])
                .map(tensor_i64_values)
                .transpose()?
                .or_else(|| constant_axes.get(&node.input[1]).cloned())
                .with_context(|| {
                    format!("ReduceMean {} has a non-constant axes input", node.name)
                })?;
            let mut rewritten = node.clone();
            rewritten.input.truncate(1);
            rewritten
                .attribute
                .retain(|attribute| attribute.name != "axes");
            rewritten.attribute.push(candle_onnx::onnx::AttributeProto {
                name: "axes".into(),
                r#type: candle_onnx::onnx::attribute_proto::AttributeType::Ints as i32,
                ints: axes,
                ..Default::default()
            });
            replacement_nodes.push(rewritten);
            continue;
        }
        if node.op_type == "LayerNormalization" {
            let x = node
                .input
                .first()
                .context("LayerNormalization has no input")?
                .clone();
            let scale = node
                .input
                .get(1)
                .context("LayerNormalization has no scale")?
                .clone();
            let bias = node
                .input
                .get(2)
                .context("LayerNormalization has no bias")?
                .clone();
            let y = node
                .output
                .first()
                .context("LayerNormalization has no output")?
                .clone();
            if node.output.len() > 1 && node.output[1..].iter().any(|name| !name.is_empty()) {
                bail!(
                    "LayerNormalization auxiliary outputs are not used by the current Candle rewrite"
                );
            }
            let axis = node
                .attribute
                .iter()
                .find(|attribute| attribute.name == "axis")
                .map(|attribute| attribute.i)
                .unwrap_or(-1);
            let epsilon = node
                .attribute
                .iter()
                .find(|attribute| attribute.name == "epsilon")
                .map(|attribute| attribute.f)
                .unwrap_or(1e-5);
            let mean = format!("{y}__candle_mean");
            let centered = format!("{y}__candle_centered");
            let squared = format!("{y}__candle_squared");
            let variance = format!("{y}__candle_variance");
            let variance_eps = format!("{y}__candle_variance_eps");
            let std = format!("{y}__candle_std");
            let normalized = format!("{y}__candle_normalized");
            let scaled = format!("{y}__candle_scaled");
            let epsilon_name = format!("{y}__candle_epsilon");

            replacement_nodes.push(reduce_mean_node(&x, &mean, axis, &node.name));
            replacement_nodes.push(binary_node("Sub", &x, &mean, &centered, &node.name));
            replacement_nodes.push(binary_node(
                "Mul", &centered, &centered, &squared, &node.name,
            ));
            replacement_nodes.push(reduce_mean_node(&squared, &variance, axis, &node.name));
            replacement_weights.push(TensorProto {
                name: epsilon_name.clone(),
                dims: vec![1],
                data_type: DataType::Float as i32,
                float_data: vec![epsilon],
                ..Default::default()
            });
            replacement_nodes.push(binary_node(
                "Add",
                &variance,
                &epsilon_name,
                &variance_eps,
                &node.name,
            ));
            replacement_nodes.push(unary_node("Sqrt", &variance_eps, &std, &node.name));
            replacement_nodes.push(binary_node("Div", &centered, &std, &normalized, &node.name));
            replacement_nodes.push(binary_node("Mul", &normalized, &scale, &scaled, &node.name));
            replacement_nodes.push(binary_node("Add", &scaled, &bias, &y, &node.name));
            continue;
        }
        if node.op_type != "DequantizeLinear" || node.input.len() < 2 || node.output.is_empty() {
            replacement_nodes.push(node.clone());
            continue;
        }
        let Some(weight) = source.get(&node.input[0]) else {
            replacement_nodes.push(node.clone());
            continue;
        };
        if DataType::try_from(weight.data_type).ok() != Some(DataType::Int8) {
            replacement_nodes.push(node.clone());
            continue;
        }
        let Some(scale) = source.get(&node.input[1]) else {
            bail!(
                "int8 DequantizeLinear {} has no constant scale initializer",
                node.name
            );
        };
        let dims: Vec<usize> = weight
            .dims
            .iter()
            .map(|dim| usize::try_from(*dim))
            .collect::<std::result::Result<_, _>>()
            .context("negative int8 weight dimension")?;
        let quantized = tensor_i8_values(weight)?;
        let scales = tensor_f32_values(scale)?;
        let zero_points = if let Some(name) = node.input.get(2).filter(|name| !name.is_empty()) {
            source
                .get(name)
                .map(tensor_i8_values)
                .transpose()?
                .unwrap_or_else(|| vec![0])
        } else {
            vec![0]
        };
        let axis = node
            .attribute
            .iter()
            .find(|attribute| attribute.name == "axis")
            .map(|attribute| attribute.i as isize)
            .unwrap_or(1);
        let axis = if axis < 0 {
            (dims.len() as isize + axis) as usize
        } else {
            axis as usize
        };
        if scales.is_empty() || (scales.len() != 1 && axis >= dims.len()) {
            bail!("invalid per-channel scale shape for {}", node.name);
        }
        let axis_stride = if scales.len() == 1 {
            1
        } else {
            dims.iter().skip(axis + 1).product::<usize>().max(1)
        };
        if scales.len() > 1 && dims[axis] != scales.len() {
            bail!(
                "scale length {} does not match axis {} of {}",
                scales.len(),
                axis,
                node.name
            );
        }
        if zero_points.len() != 1 && zero_points.len() != scales.len() {
            bail!("zero-point shape does not match scales for {}", node.name);
        }
        if quantized.len() != dims.iter().product::<usize>() {
            bail!(
                "int8 weight size does not match dimensions for {}",
                node.name
            );
        }
        let mut values = Vec::with_capacity(quantized.len());
        for (index, quantized_value) in quantized.into_iter().enumerate() {
            let channel = if scales.len() == 1 {
                0
            } else {
                (index / axis_stride) % dims[axis]
            };
            let zero = zero_points[if zero_points.len() == 1 { 0 } else { channel }];
            values.push((i16::from(quantized_value) - i16::from(zero)) as f32 * scales[channel]);
        }
        replacement_weights.push(TensorProto {
            name: node.output[0].clone(),
            dims: weight.dims.clone(),
            data_type: DataType::Float as i32,
            float_data: values,
            ..Default::default()
        });
    }

    graph.node = replacement_nodes;
    graph.initializer.extend(replacement_weights);
    Ok(())
}

/// Prepare a CUDA-only mixed precision copy of the converted denoiser. Each
/// matrix multiply runs in F16, while the surrounding graph stays F32.
#[cfg(feature = "cuda")]
pub(crate) fn prepare_candle_f16_matmul_model(source: &Path, destination: &Path) -> Result<()> {
    let mut proto = candle_onnx::read_file(source)
        .with_context(|| format!("reading converted model {}", source.display()))?;
    let graph = proto.graph.as_mut().context("ONNX model has no graph")?;
    rewrite_matmul_to_f16(graph)?;
    std::fs::write(destination, proto.encode_to_vec()).with_context(|| {
        format!(
            "writing CUDA mixed precision cache {}",
            destination.display()
        )
    })
}

#[cfg(feature = "cuda")]
fn rewrite_matmul_to_f16(graph: &mut candle_onnx::onnx::GraphProto) -> Result<()> {
    use candle_onnx::onnx::attribute_proto::AttributeType;

    let cast = |input: String, output: String, name: String, dtype: DataType| {
        candle_onnx::onnx::NodeProto {
            input: vec![input],
            output: vec![output],
            name,
            op_type: "Cast".into(),
            attribute: vec![candle_onnx::onnx::AttributeProto {
                name: "to".into(),
                r#type: AttributeType::Int as i32,
                i: dtype as i64,
                ..Default::default()
            }],
            ..Default::default()
        }
    };
    let mut nodes = Vec::with_capacity(graph.node.len() + 3 * 85);
    for mut node in std::mem::take(&mut graph.node) {
        if node.op_type != "MatMul" {
            nodes.push(node);
            continue;
        }
        if node.input.len() != 2 || node.output.len() != 1 {
            bail!("unsupported MatMul signature in {}", node.name);
        }
        let output = node.output[0].clone();
        let lhs = format!("{output}__candle_lhs_f16");
        let rhs = format!("{output}__candle_rhs_f16");
        let product = format!("{output}__candle_product_f16");
        nodes.push(cast(
            node.input[0].clone(),
            lhs.clone(),
            format!("{}__candle_lhs_cast", node.name),
            DataType::Float16,
        ));
        nodes.push(cast(
            node.input[1].clone(),
            rhs.clone(),
            format!("{}__candle_rhs_cast", node.name),
            DataType::Float16,
        ));
        node.input = vec![lhs, rhs];
        node.output[0] = product.clone();
        nodes.push(node.clone());
        nodes.push(cast(
            product,
            output,
            format!("{}__candle_output_cast", node.name),
            DataType::Float,
        ));
    }
    graph.node = nodes;
    Ok(())
}

/// Candle's ONNX evaluator materializes `Constant` node tensors on CPU. Fold
/// constants into initializers so CandleGraph::load places them on the same
/// device as model inputs and learned weights (required for CUDA execution).
fn fold_constant_nodes(proto: &mut ModelProto) -> Result<()> {
    let graph = proto.graph.as_mut().context("ONNX model has no graph")?;
    let mut nodes = Vec::with_capacity(graph.node.len());
    let mut initializers = Vec::new();
    for node in &graph.node {
        if node.op_type != "Constant" || node.output.is_empty() {
            nodes.push(node.clone());
            continue;
        }
        let name = node.output[0].clone();
        let Some(attribute) = node.attribute.first() else {
            bail!("Constant node {} has no value attribute", node.name);
        };
        let mut tensor = match attribute.name.as_str() {
            "value" => attribute
                .t
                .clone()
                .context("Constant value has no tensor")?,
            "value_float" => TensorProto {
                data_type: DataType::Float as i32,
                float_data: vec![attribute.f],
                ..Default::default()
            },
            "value_int" => TensorProto {
                data_type: DataType::Int64 as i32,
                int64_data: vec![attribute.i],
                ..Default::default()
            },
            "value_floats" => TensorProto {
                dims: vec![attribute.floats.len() as i64],
                data_type: DataType::Float as i32,
                float_data: attribute.floats.clone(),
                ..Default::default()
            },
            "value_ints" => TensorProto {
                dims: vec![attribute.ints.len() as i64],
                data_type: DataType::Int64 as i32,
                int64_data: attribute.ints.clone(),
                ..Default::default()
            },
            _ => {
                nodes.push(node.clone());
                continue;
            }
        };
        if node.output.len() != 1 {
            bail!("Constant node {} has multiple outputs", node.name);
        }
        tensor.name = name;
        initializers.push(tensor);
    }
    graph.node = nodes;
    graph.initializer.extend(initializers);
    Ok(())
}

/// Express Sigmoid with elementwise operators supported by Candle's CPU and CUDA evaluators.
fn rewrite_sigmoid(proto: &mut ModelProto) -> Result<()> {
    let graph = proto.graph.as_mut().context("ONNX model has no graph")?;
    let negative_one = "__slackmoji_model_negative_one";
    let one = "__slackmoji_model_one";
    let mut nodes = Vec::with_capacity(graph.node.len());
    let mut rewritten = false;
    for node in &graph.node {
        if node.op_type != "Sigmoid" {
            nodes.push(node.clone());
            continue;
        }
        let input = node.input.first().context("Sigmoid has no input")?;
        let output = node.output.first().context("Sigmoid has no output")?;
        if node.output.len() != 1 {
            bail!("Sigmoid auxiliary outputs are not supported");
        }
        let negated = format!("{output}__candle_negated");
        let exp = format!("{output}__candle_exp");
        let denominator = format!("{output}__candle_denominator");
        nodes.push(binary_node(
            "Mul",
            input,
            negative_one,
            &negated,
            &node.name,
        ));
        nodes.push(unary_node("Exp", &negated, &exp, &node.name));
        nodes.push(binary_node("Add", &exp, one, &denominator, &node.name));
        nodes.push(binary_node("Div", one, &denominator, output, &node.name));
        rewritten = true;
    }
    if rewritten {
        for (name, value) in [(negative_one, -1.0f32), (one, 1.0f32)] {
            graph.initializer.push(TensorProto {
                name: name.into(),
                dims: vec![1],
                data_type: DataType::Float as i32,
                float_data: vec![value],
                ..Default::default()
            });
        }
    }
    graph.node = nodes;
    Ok(())
}

/// Convert Gemm to MatMul plus optional scaled/Add bias operations.
fn rewrite_gemm(proto: &mut ModelProto) -> Result<()> {
    let graph = proto.graph.as_mut().context("ONNX model has no graph")?;
    let mut nodes = Vec::with_capacity(graph.node.len());
    let mut scalars = Vec::<TensorProto>::new();
    for node in &graph.node {
        if node.op_type != "Gemm" {
            nodes.push(node.clone());
            continue;
        }
        if node.output.len() != 1 || node.input.len() < 2 {
            bail!("unsupported Gemm signature in {}", node.name);
        }
        let output = &node.output[0];
        let alpha = node
            .attribute
            .iter()
            .find(|a| a.name == "alpha")
            .map(|a| a.f)
            .unwrap_or(1.0);
        let beta = node
            .attribute
            .iter()
            .find(|a| a.name == "beta")
            .map(|a| a.f)
            .unwrap_or(1.0);
        let trans_a = node
            .attribute
            .iter()
            .find(|a| a.name == "transA")
            .map(|a| a.i)
            .unwrap_or(0)
            != 0;
        let trans_b = node
            .attribute
            .iter()
            .find(|a| a.name == "transB")
            .map(|a| a.i)
            .unwrap_or(0)
            != 0;
        let mut a = node.input[0].clone();
        let mut b = node.input[1].clone();
        if trans_a {
            let transposed = format!("{output}__candle_transpose_a");
            nodes.push(transpose_2d_node(&a, &transposed, &node.name));
            a = transposed;
        }
        if trans_b {
            let transposed = format!("{output}__candle_transpose_b");
            nodes.push(transpose_2d_node(&b, &transposed, &node.name));
            b = transposed;
        }
        let has_bias = node.input.get(2).is_some_and(|c| !c.is_empty());
        let product = if alpha == 1.0 && !has_bias {
            output.clone()
        } else {
            format!("{output}__candle_matmul")
        };
        nodes.push(binary_node("MatMul", &a, &b, &product, &node.name));
        let mut accumulated = product;
        if alpha != 1.0 {
            let scalar = format!("{output}__candle_alpha");
            scalars.push(scalar_initializer(&scalar, alpha));
            let scaled = format!("{output}__candle_scaled_product");
            nodes.push(binary_node(
                "Mul",
                &accumulated,
                &scalar,
                &scaled,
                &node.name,
            ));
            accumulated = scaled;
        }
        if let Some(c) = node.input.get(2).filter(|name| !name.is_empty()) {
            let bias = if beta == 1.0 {
                c.clone()
            } else {
                let scalar = format!("{output}__candle_beta");
                scalars.push(scalar_initializer(&scalar, beta));
                let scaled_bias = format!("{output}__candle_scaled_bias");
                nodes.push(binary_node("Mul", c, &scalar, &scaled_bias, &node.name));
                scaled_bias
            };
            nodes.push(binary_node("Add", &accumulated, &bias, output, &node.name));
        } else if accumulated != *output {
            nodes.push(unary_node("Identity", &accumulated, output, &node.name));
        }
    }
    graph.node = nodes;
    graph.initializer.extend(scalars);
    Ok(())
}

/// Fuse the normalization core for RMSNorm patterns whose learned affine is
/// separated from the normalization by a cast or other graph operation.
fn rewrite_rmsnorm_core(proto: &mut ModelProto) -> Result<usize> {
    use candle_onnx::onnx::{AttributeProto, attribute_proto::AttributeType};

    let graph = proto.graph.as_mut().context("ONNX model has no graph")?;
    let initializers: HashMap<String, TensorProto> = graph
        .initializer
        .iter()
        .cloned()
        .map(|tensor| (tensor.name.clone(), tensor))
        .collect();
    let mut producer = HashMap::<String, usize>::new();
    let mut consumers = HashMap::<String, Vec<usize>>::new();
    for (index, node) in graph.node.iter().enumerate() {
        for output in &node.output {
            producer.insert(output.clone(), index);
        }
        for input in node.input.iter().filter(|input| !input.is_empty()) {
            consumers.entry(input.clone()).or_default().push(index);
        }
    }
    let scalar_f32 = |name: &str| -> Result<Option<f32>> {
        let Some(proto) = initializers.get(name) else {
            return Ok(None);
        };
        if DataType::try_from(proto.data_type).ok() != Some(DataType::Float) {
            return Ok(None);
        }
        let tensor = candle_onnx::eval::get_tensor(proto, name)?;
        let values = tensor.flatten_all()?.to_vec1::<f32>()?;
        Ok((values.len() == 1).then_some(values[0]))
    };
    let only_consumer = |value: &str| -> Option<usize> {
        let uses = consumers.get(value)?;
        (uses.len() == 1).then_some(uses[0])
    };
    let node_output = |index: usize| -> Option<&str> {
        graph.node.get(index)?.output.first().map(String::as_str)
    };
    let node_input = |index: usize, position: usize| -> Option<&str> {
        graph
            .node
            .get(index)?
            .input
            .get(position)
            .map(String::as_str)
    };

    let mut replacement_at = HashMap::<usize, candle_onnx::onnx::NodeProto>::new();
    let mut removed = std::collections::HashSet::<usize>::new();
    for (reduce_index, reduce) in graph.node.iter().enumerate() {
        if reduce.op_type != "ReduceMean"
            || reduce.input.len() != 1
            || reduce.output.len() != 1
            || reduce
                .attribute
                .iter()
                .find(|attribute| attribute.name == "keepdims")
                .is_some_and(|attribute| attribute.i != 1)
            || !reduce
                .attribute
                .iter()
                .find(|attribute| attribute.name == "axes")
                .is_some_and(|attribute| attribute.ints.as_slice() == [-1])
        {
            continue;
        }
        let Some(&square_index) = producer.get(&reduce.input[0]) else {
            continue;
        };
        let square = &graph.node[square_index];
        if square.op_type != "Mul"
            || square.input.len() != 2
            || square.input[0] != square.input[1]
            || node_output(square_index) != Some(reduce.input[0].as_str())
        {
            continue;
        }
        let x = square.input[0].as_str();
        let Some(add_index) = only_consumer(&reduce.output[0]) else {
            continue;
        };
        let add = &graph.node[add_index];
        if add.op_type != "Add" || add.input.len() != 2 {
            continue;
        }
        let epsilon_name = if add.input[0] == reduce.output[0] {
            add.input[1].as_str()
        } else if add.input[1] == reduce.output[0] {
            add.input[0].as_str()
        } else {
            continue;
        };
        let Some(epsilon) = scalar_f32(epsilon_name)? else {
            continue;
        };
        let Some(sqrt_index) = node_output(add_index).and_then(only_consumer) else {
            continue;
        };
        let sqrt = &graph.node[sqrt_index];
        if sqrt.op_type != "Sqrt" || node_input(sqrt_index, 0) != node_output(add_index) {
            continue;
        }
        let Some(div_index) = node_output(sqrt_index).and_then(only_consumer) else {
            continue;
        };
        let div = &graph.node[div_index];
        if div.op_type != "Div" || div.input.len() != 2 {
            continue;
        }
        let sqrt_output = node_output(sqrt_index).unwrap_or_default();
        let numerator_name = if div.input[1] == sqrt_output {
            div.input[0].as_str()
        } else if div.input[0] == sqrt_output {
            div.input[1].as_str()
        } else {
            continue;
        };
        let Some(numerator) = scalar_f32(numerator_name)? else {
            continue;
        };
        let Some(mul_index) = node_output(div_index).and_then(only_consumer) else {
            continue;
        };
        let mul = &graph.node[mul_index];
        if mul.op_type != "Mul" || mul.input.len() != 2 || mul.output.len() != 1 {
            continue;
        }
        if !((mul.input[0] == x && mul.input[1] == node_output(div_index).unwrap_or_default())
            || (mul.input[1] == x && mul.input[0] == node_output(div_index).unwrap_or_default()))
        {
            continue;
        }
        removed.extend([square_index, reduce_index, add_index, sqrt_index, div_index]);
        let mut replace_at = mul_index;
        let mut replacement = candle_onnx::onnx::NodeProto {
            input: vec![x.to_owned()],
            output: mul.output.clone(),
            name: format!("{}/slackmoji_rms_core", mul.name),
            op_type: "SlackMojiRmsNormCore".into(),
            attribute: vec![
                AttributeProto {
                    name: "epsilon".into(),
                    r#type: AttributeType::Float as i32,
                    f: epsilon,
                    ..Default::default()
                },
                AttributeProto {
                    name: "numerator".into(),
                    r#type: AttributeType::Float as i32,
                    f: numerator,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        // The 16 block norms have a no-op Cast-to-F32 followed by learned
        // scale and bias. Fuse that tail only when each intermediate has one
        // consumer, while preserving the original operation output name.
        let mut first_tail = node_output(mul_index).and_then(only_consumer);
        let mut tail_value = node_output(mul_index).unwrap_or_default();
        let mut tail_removed = Vec::new();
        if let Some(cast_index) = first_tail {
            let cast = &graph.node[cast_index];
            let cast_to_f32 = cast.op_type == "Cast"
                && cast.attribute.iter().any(|attribute| {
                    attribute.name == "to" && attribute.i == DataType::Float as i64
                });
            if cast_to_f32 && cast.input.first().is_some_and(|input| input == tail_value) {
                tail_removed.push(cast_index);
                tail_value = node_output(cast_index).unwrap_or_default();
                first_tail = only_consumer(tail_value);
            }
        }
        if let Some(scale_index) = first_tail {
            let scale_mul = &graph.node[scale_index];
            if scale_mul.op_type == "Mul"
                && scale_mul.input.len() == 2
                && scale_mul.output.len() == 1
            {
                let scale_name = if scale_mul.input[0] == tail_value {
                    scale_mul.input[1].as_str()
                } else if scale_mul.input[1] == tail_value {
                    scale_mul.input[0].as_str()
                } else {
                    ""
                };
                if !scale_name.is_empty() {
                    if let Some(bias_index) = node_output(scale_index).and_then(only_consumer) {
                        let affine_add = &graph.node[bias_index];
                        if affine_add.op_type == "Add"
                            && affine_add.input.len() == 2
                            && affine_add.output.len() == 1
                        {
                            let bias_name = if affine_add.input[0] == scale_mul.output[0] {
                                affine_add.input[1].as_str()
                            } else if affine_add.input[1] == scale_mul.output[0] {
                                affine_add.input[0].as_str()
                            } else {
                                ""
                            };
                            if !bias_name.is_empty() {
                                replace_at = bias_index;
                                replacement = candle_onnx::onnx::NodeProto {
                                    input: vec![
                                        x.to_owned(),
                                        scale_name.to_owned(),
                                        bias_name.to_owned(),
                                    ],
                                    output: affine_add.output.clone(),
                                    name: format!("{}/slackmoji_rms_affine", affine_add.name),
                                    op_type: "SlackMojiRmsNormAffine".into(),
                                    attribute: vec![
                                        AttributeProto {
                                            name: "epsilon".into(),
                                            r#type: AttributeType::Float as i32,
                                            f: epsilon,
                                            ..Default::default()
                                        },
                                        AttributeProto {
                                            name: "numerator".into(),
                                            r#type: AttributeType::Float as i32,
                                            f: numerator,
                                            ..Default::default()
                                        },
                                    ],
                                    ..Default::default()
                                };
                                removed.extend(tail_removed);
                                removed.extend([mul_index, scale_index]);
                            }
                        }
                    }
                }
            }
        }
        replacement_at.insert(replace_at, replacement);
    }
    if replacement_at.is_empty() {
        return Ok(0);
    }
    let fused = replacement_at.len();
    let mut rewritten = Vec::with_capacity(graph.node.len() - removed.len());
    for (index, node) in graph.node.drain(..).enumerate() {
        if removed.contains(&index) {
            continue;
        }
        rewritten.push(replacement_at.remove(&index).unwrap_or(node));
    }
    graph.node = rewritten;
    Ok(fused)
}

/// Collapse the exported Sigmoid(x) * x pattern into one SiLU node. The
/// fetch-converted graph spells Sigmoid as x * -1 -> Exp -> +1 -> 1 / x, and
/// the following Mul applies the activation to x. All intermediate values
/// must have exactly one consumer so the rewrite preserves other graph uses.
fn rewrite_silu(proto: &mut ModelProto) -> Result<usize> {
    let graph = proto.graph.as_mut().context("ONNX model has no graph")?;
    let initializers: HashMap<String, TensorProto> = graph
        .initializer
        .iter()
        .cloned()
        .map(|tensor| (tensor.name.clone(), tensor))
        .collect();
    let mut producer = HashMap::<String, usize>::new();
    let mut consumers = HashMap::<String, Vec<usize>>::new();
    for (index, node) in graph.node.iter().enumerate() {
        for output in &node.output {
            producer.insert(output.clone(), index);
        }
        for input in node.input.iter().filter(|input| !input.is_empty()) {
            consumers.entry(input.clone()).or_default().push(index);
        }
    }
    let scalar_f32 = |name: &str| -> Result<Option<f32>> {
        let Some(proto) = initializers.get(name) else {
            return Ok(None);
        };
        let data_type = DataType::try_from(proto.data_type).ok();
        if !matches!(data_type, Some(DataType::Float | DataType::Float16)) {
            return Ok(None);
        }
        let tensor = candle_onnx::eval::get_tensor(proto, name)?;
        let values = tensor.flatten_all()?.to_vec1::<f32>()?;
        Ok((values.len() == 1).then_some(values[0]))
    };
    let only_consumer = |value: &str| -> Option<usize> {
        let uses = consumers.get(value)?;
        (uses.len() == 1).then_some(uses[0])
    };
    let node_output = |index: usize| -> Option<&str> {
        graph.node.get(index)?.output.first().map(String::as_str)
    };
    let initializer_scalar_is = |name: &str, expected: f32| -> Result<bool> {
        Ok(scalar_f32(name)?.is_some_and(|value| (value - expected).abs() <= f32::EPSILON))
    };

    let mut replacement_at = HashMap::<usize, candle_onnx::onnx::NodeProto>::new();
    let mut removed = std::collections::HashSet::<usize>::new();
    for (div_index, div) in graph.node.iter().enumerate() {
        if div.op_type != "Div" || div.input.len() != 2 || div.output.len() != 1 {
            continue;
        }
        let Some(add_index) = producer.get(&div.input[1]).copied() else {
            continue;
        };
        let add = &graph.node[add_index];
        if add.op_type != "Add"
            || add.input.len() != 2
            || node_output(add_index) != Some(div.input[1].as_str())
        {
            continue;
        }
        if !initializer_scalar_is(&div.input[0], 1.0)? {
            continue;
        }
        let (exp_index, add_one) = if producer
            .get(&add.input[0])
            .is_some_and(|index| graph.node[*index].op_type == "Exp")
        {
            (*producer.get(&add.input[0]).unwrap(), add.input[1].as_str())
        } else if producer
            .get(&add.input[1])
            .is_some_and(|index| graph.node[*index].op_type == "Exp")
        {
            (*producer.get(&add.input[1]).unwrap(), add.input[0].as_str())
        } else {
            continue;
        };
        if !initializer_scalar_is(add_one, 1.0)? {
            continue;
        }
        let exp = &graph.node[exp_index];
        if exp.input.len() != 1
            || node_output(exp_index)
                != Some(if add.input[0] == exp.output[0] {
                    add.input[0].as_str()
                } else {
                    add.input[1].as_str()
                })
        {
            continue;
        }
        let Some(negative_index) = producer.get(&exp.input[0]).copied() else {
            continue;
        };
        let negative = &graph.node[negative_index];
        if negative.op_type != "Mul" || negative.input.len() != 2 {
            continue;
        }
        let x = if initializer_scalar_is(&negative.input[0], -1.0)? {
            negative.input[1].as_str()
        } else if initializer_scalar_is(&negative.input[1], -1.0)? {
            negative.input[0].as_str()
        } else {
            continue;
        };
        let Some(silu_index) = node_output(div_index).and_then(only_consumer) else {
            continue;
        };
        let silu = &graph.node[silu_index];
        if silu.op_type != "Mul"
            || silu.input.len() != 2
            || silu.output.len() != 1
            || !((silu.input[0] == x && silu.input[1] == div.output[0])
                || (silu.input[1] == x && silu.input[0] == div.output[0]))
        {
            continue;
        }
        let internal_chain = [
            (node_output(negative_index), exp_index),
            (node_output(exp_index), add_index),
            (node_output(add_index), div_index),
        ];
        if internal_chain
            .iter()
            .any(|(value, expected)| value.and_then(only_consumer) != Some(*expected))
        {
            continue;
        }
        if graph.output.iter().any(|output| {
            internal_chain
                .iter()
                .any(|(value, _)| value.is_some_and(|value| output.name == value))
        }) {
            continue;
        }

        replacement_at.insert(
            silu_index,
            candle_onnx::onnx::NodeProto {
                input: vec![x.to_owned()],
                output: silu.output.clone(),
                name: format!("{}/slackmoji_silu", silu.name),
                op_type: "SlackMojiSilu".into(),
                ..Default::default()
            },
        );
        removed.extend([negative_index, exp_index, add_index, div_index]);
    }
    if replacement_at.is_empty() {
        return Ok(0);
    }
    let fused = replacement_at.len();
    let mut rewritten = Vec::with_capacity(graph.node.len() - removed.len());
    for (index, node) in graph.node.drain(..).enumerate() {
        if removed.contains(&index) {
            continue;
        }
        rewritten.push(replacement_at.remove(&index).unwrap_or(node));
    }
    graph.node = rewritten;
    Ok(fused)
}

fn scalar_initializer(name: &str, value: f32) -> TensorProto {
    TensorProto {
        name: name.into(),
        dims: vec![1],
        data_type: DataType::Float as i32,
        float_data: vec![value],
        ..Default::default()
    }
}

fn transpose_2d_node(input: &str, output: &str, name: &str) -> candle_onnx::onnx::NodeProto {
    use candle_onnx::onnx::{AttributeProto, attribute_proto::AttributeType};
    candle_onnx::onnx::NodeProto {
        input: vec![input.to_owned()],
        output: vec![output.to_owned()],
        name: format!("{name}/candle_transpose"),
        op_type: "Transpose".into(),
        attribute: vec![AttributeProto {
            name: "perm".into(),
            r#type: AttributeType::Ints as i32,
            ints: vec![1, 0],
            ..Default::default()
        }],
        ..Default::default()
    }
}

/// Rewrite ConstantOfShape to Expand from a singleton initializer for the dynamic shape.
fn rewrite_constant_of_shape(proto: &mut ModelProto) -> Result<()> {
    let graph = proto.graph.as_mut().context("ONNX model has no graph")?;
    let mut nodes = Vec::with_capacity(graph.node.len());
    let mut values = Vec::new();
    for node in &graph.node {
        if node.op_type != "ConstantOfShape" {
            nodes.push(node.clone());
            continue;
        }
        if node.input.len() != 1 || node.output.len() != 1 {
            bail!("unsupported ConstantOfShape signature in {}", node.name);
        }
        let name = format!("{}__cuda_fill_value", node.output[0]);
        let value = if let Some(tensor) = node
            .attribute
            .iter()
            .find(|attribute| attribute.name == "value")
            .and_then(|attribute| attribute.t.as_ref())
        {
            let mut tensor = tensor.clone();
            tensor.name = name.clone();
            tensor
        } else {
            scalar_initializer(&name, 0.0)
        };
        values.push(value);
        nodes.push(binary_node(
            "Expand",
            &name,
            &node.input[0],
            &node.output[0],
            &node.name,
        ));
    }
    graph.node = nodes;
    graph.initializer.extend(values);
    Ok(())
}

fn reduce_mean_node(
    input: &str,
    output: &str,
    axis: i64,
    name: &str,
) -> candle_onnx::onnx::NodeProto {
    use candle_onnx::onnx::{AttributeProto, attribute_proto::AttributeType};
    candle_onnx::onnx::NodeProto {
        input: vec![input.to_owned()],
        output: vec![output.to_owned()],
        name: format!("{name}/candle_reduce_mean"),
        op_type: "ReduceMean".into(),
        attribute: vec![
            AttributeProto {
                name: "axes".into(),
                r#type: AttributeType::Ints as i32,
                ints: vec![axis],
                ..Default::default()
            },
            AttributeProto {
                name: "keepdims".into(),
                r#type: AttributeType::Int as i32,
                i: 1,
                ..Default::default()
            },
        ],
        ..Default::default()
    }
}

fn unary_node(op: &str, input: &str, output: &str, name: &str) -> candle_onnx::onnx::NodeProto {
    candle_onnx::onnx::NodeProto {
        input: vec![input.to_owned()],
        output: vec![output.to_owned()],
        name: format!("{name}/candle_{op}"),
        op_type: op.into(),
        ..Default::default()
    }
}

fn binary_node(
    op: &str,
    left: &str,
    right: &str,
    output: &str,
    name: &str,
) -> candle_onnx::onnx::NodeProto {
    candle_onnx::onnx::NodeProto {
        input: vec![left.to_owned(), right.to_owned()],
        output: vec![output.to_owned()],
        name: format!("{name}/candle_{op}"),
        op_type: op.into(),
        ..Default::default()
    }
}

fn tensor_i8_values(tensor: &TensorProto) -> Result<Vec<i8>> {
    if !tensor.raw_data.is_empty() {
        return Ok(tensor.raw_data.iter().map(|value| *value as i8).collect());
    }
    if !tensor.int32_data.is_empty() {
        return tensor
            .int32_data
            .iter()
            .map(|value| {
                i8::try_from(*value).context("int8 initializer value exceeds signed 8-bit range")
            })
            .collect();
    }
    bail!("int8 initializer {} has no inline data", tensor.name)
}

fn tensor_i64_values(tensor: &TensorProto) -> Result<Vec<i64>> {
    if !tensor.int64_data.is_empty() {
        return Ok(tensor.int64_data.clone());
    }
    if !tensor.raw_data.is_empty() {
        let chunks = tensor.raw_data.chunks_exact(8);
        if !chunks.remainder().is_empty() {
            bail!("int64 tensor {} has invalid data", tensor.name);
        }
        return Ok(chunks
            .map(|bytes| i64::from_le_bytes(bytes.try_into().expect("8-byte chunk")))
            .collect());
    }
    bail!("int64 tensor {} has no inline data", tensor.name)
}

fn tensor_f32_values(tensor: &TensorProto) -> Result<Vec<f32>> {
    match DataType::try_from(tensor.data_type).context("invalid scale data type")? {
        DataType::Float if !tensor.float_data.is_empty() => Ok(tensor.float_data.clone()),
        DataType::Float if !tensor.raw_data.is_empty() => {
            let chunks = tensor.raw_data.chunks_exact(4);
            if !chunks.remainder().is_empty() {
                bail!("scale initializer {} has invalid float data", tensor.name);
            }
            Ok(chunks
                .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("4-byte chunk")))
                .collect())
        }
        DataType::Float16 if !tensor.raw_data.is_empty() => {
            let chunks = tensor.raw_data.chunks_exact(2);
            if !chunks.remainder().is_empty() {
                bail!("scale initializer {} has invalid float16 data", tensor.name);
            }
            Ok(chunks
                .map(|bytes| {
                    f32::from(half::f16::from_bits(u16::from_le_bytes(
                        bytes.try_into().expect("2-byte chunk"),
                    )))
                })
                .collect())
        }
        other => bail!("unsupported scale type {other:?} in {}", tensor.name),
    }
}

pub struct SlackMoji {
    text_encoder: Mutex<CandleGraph>,
    denoiser: Mutex<CandleGraph>,
    tokenizer: Tokenizer,
    palette: Vec<[u8; 4]>,
    selftest: SelfTestFile,
    text_device: Device,
    device: Device,
}

impl SlackMoji {
    /// Load the pinned public models, downloading incomplete or missing files
    /// to `config.model_dir` before creating Candle graph evaluators.
    pub fn new(config: Config) -> Result<Self> {
        download::ensure_models(&config.model_dir)?;
        let tokenizer =
            Tokenizer::from_file(download::model_file(&config.model_dir, "tokenizer.json"))
                .map_err(|error| anyhow::anyhow!("loading CLIP tokenizer: {error}"))?;
        let palette_file: PaletteFile = serde_json::from_slice(
            &std::fs::read(download::model_file(&config.model_dir, "palette.json"))
                .context("reading Tessera palette")?,
        )
        .context("parsing Tessera palette.json")?;
        if palette_file.palette_rgba.len() != PALETTE_SIZE {
            bail!("Tessera palette must contain exactly {PALETTE_SIZE} colors");
        }
        let selftest: SelfTestFile = serde_json::from_slice(
            &std::fs::read(download::model_file(&config.model_dir, "selftest.json"))
                .context("reading Tessera model self-test")?,
        )
        .context("parsing Tessera selftest.json")?;
        if selftest.ids.len() != TEXT_LEN
            || selftest.argmax.len() != PIXELS
            || selftest.top.len() != PIXELS
        {
            bail!("Tessera self-test vectors have unexpected lengths");
        }

        let (device, text_device, text_encoder, denoiser) = load_models(&config)?;
        Ok(Self {
            text_encoder: Mutex::new(text_encoder),
            denoiser: Mutex::new(denoiser),
            tokenizer,
            palette: palette_file.palette_rgba,
            selftest,
            text_device,
            device,
        })
    }

    /// Evaluate the model against the upstream's published one-pass logit
    /// reference. This checks graph execution, CLIP input handling and output
    /// layout; it does not test stochastic sampling or visual quality.
    pub fn self_test(&self) -> Result<SelfTestResult> {
        let (states, pooled) = self.encode_text(&self.selftest.ids)?;
        let states = states.flatten_all()?.to_vec1::<f32>()?;
        let pooled = pooled.flatten_all()?.to_vec1::<f32>()?;
        let logits = self.run_denoiser(
            1,
            vec![MASK; PIXELS],
            states,
            pooled,
            vec![1.0],
            vec![0.0; PIXELS * PALETTE_SIZE],
            vec![false],
        )?;
        let mut matching_argmax = 0;
        let mut total_error = 0.0f64;
        for pixel in 0..PIXELS {
            let row = &logits[pixel * PALETTE_SIZE..(pixel + 1) * PALETTE_SIZE];
            let (argmax, top) = row
                .iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
                .context("empty Tessera logit row")?;
            if argmax == self.selftest.argmax[pixel] {
                matching_argmax += 1;
            }
            total_error += f64::from((*top - self.selftest.top[pixel]).abs());
        }
        Ok(SelfTestResult {
            matching_argmax,
            total: PIXELS,
            mean_top_logit_error: total_error / PIXELS as f64,
        })
    }

    /// Generate 16x16 palette-token sprites from a short text prompt.
    pub fn generate(&self, prompt: &str, options: &GenerateOptions) -> Result<Vec<Sprite>> {
        validate(prompt, options)?;
        let ids = self.encode_ids(prompt)?;
        let (text_states, text_pooled) = self.encode_text(&ids)?;
        let tokens = self.sample(&text_states, &text_pooled, options)?;

        tokens
            .into_iter()
            .map(|tokens| {
                let rgba = expand_palette(&tokens, &self.palette, options.size)?;
                Ok(Sprite {
                    tokens,
                    rgba,
                    size: options.size,
                })
            })
            .collect()
    }

    /// Create a transparent PNG contact sheet with sprites arranged in one row.
    pub fn generate_png(&self, prompt: &str, options: &GenerateOptions) -> Result<Vec<u8>> {
        let sprites = self.generate(prompt, options)?;
        let width = options
            .size
            .checked_mul(options.count as u32)
            .context("sprite sheet width overflows")?;
        let height = options.size;
        let mut sheet = RgbaImage::new(width, height);
        for (index, sprite) in sprites.iter().enumerate() {
            for y in 0..height as usize {
                let source = &sprite.rgba[y * height as usize * 4..(y + 1) * height as usize * 4];
                let destination = (y * width as usize + index * height as usize) * 4;
                sheet.as_mut()[destination..destination + source.len()].copy_from_slice(source);
            }
        }
        let mut output = std::io::Cursor::new(Vec::new());
        DynamicImage::ImageRgba8(sheet).write_to(&mut output, ImageFormat::Png)?;
        Ok(output.into_inner())
    }

    fn encode_ids(&self, prompt: &str) -> Result<Vec<i64>> {
        // The CLIP tokenizer carries its own Unicode normalization and BPE rules.
        let collapsed = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
        let encoding = self
            .tokenizer
            .encode(collapsed, true)
            .map_err(|error| anyhow::anyhow!("tokenizing prompt: {error}"))?;
        let mut ids: Vec<i64> = encoding.get_ids().iter().map(|id| i64::from(*id)).collect();
        let eos = *ids.last().context("CLIP tokenizer returned no end token")?;
        if ids.len() > TEXT_LEN {
            ids.truncate(TEXT_LEN - 1);
            ids.push(eos);
        }
        ids.resize(TEXT_LEN, eos);
        Ok(ids)
    }

    fn encode_text(&self, ids: &[i64]) -> Result<(Tensor, Tensor)> {
        let input = Tensor::from_vec(ids.to_vec(), (1, TEXT_LEN), &self.text_device)?;
        let model = self
            .text_encoder
            .lock()
            .map_err(|_| anyhow::anyhow!("text encoder lock poisoned"))?;
        let mut inputs = HashMap::new();
        inputs.insert("input_ids".to_owned(), input);
        let outputs = model
            .run(inputs)
            .context("running CLIP text encoder with Candle")?;
        let states = outputs
            .get("last_hidden_state")
            .context("CLIP encoder output is missing last_hidden_state")?
            .clone();
        let pooled = outputs
            .get("pooler_output")
            .context("CLIP encoder output is missing pooler_output")?
            .clone();
        if states.dims() != [1, TEXT_LEN, TEXT_DIM] || pooled.dims() != [1, TEXT_DIM] {
            bail!("CLIP text encoder output has an unexpected shape");
        }
        Ok((states, pooled))
    }

    fn sample(
        &self,
        states: &Tensor,
        pooled: &Tensor,
        options: &GenerateOptions,
    ) -> Result<Vec<Vec<u16>>> {
        #[cfg(feature = "cuda")]
        if matches!(&self.device, Device::Cuda(_)) {
            return self.sample_cuda(states, pooled, options);
        }
        self.sample_cpu(
            &states.flatten_all()?.to_vec1::<f32>()?,
            &pooled.flatten_all()?.to_vec1::<f32>()?,
            options,
        )
    }

    fn sample_cpu(
        &self,
        states: &[f32],
        pooled: &[f32],
        options: &GenerateOptions,
    ) -> Result<Vec<Vec<u16>>> {
        let n = options.count;
        let b2 = n * 2;
        let mut text_states = Vec::with_capacity(b2 * TEXT_LEN * TEXT_DIM);
        let mut text_pooled = Vec::with_capacity(b2 * TEXT_DIM);
        for _ in 0..b2 {
            text_states.extend_from_slice(states);
            text_pooled.extend_from_slice(pooled);
        }
        let drop_text: Vec<bool> = (0..b2).map(|row| row >= n).collect();
        let mut x = vec![MASK; n * PIXELS];
        let mut masked = vec![true; n * PIXELS];
        let mut sc = vec![0.0f32; b2 * PIXELS * PALETTE_SIZE];
        let mut rng = Mulberry32::new(options.seed);

        for step in 0..options.steps {
            let fraction = (step + 1) as f64 / options.steps as f64;
            let mut x2 = Vec::with_capacity(b2 * PIXELS);
            let mut ratio = Vec::with_capacity(b2);
            for sprite in 0..n {
                let row = &x[sprite * PIXELS..(sprite + 1) * PIXELS];
                x2.extend_from_slice(row);
                let masked_count = masked[sprite * PIXELS..(sprite + 1) * PIXELS]
                    .iter()
                    .filter(|v| **v)
                    .count();
                ratio.push(masked_count as f32 / PIXELS as f32);
            }
            x2.extend_from_slice(&x[..n * PIXELS]);
            ratio.extend_from_slice(&ratio[..n].to_vec());
            let logits = self.run_denoiser(
                b2,
                x2,
                text_states.clone(),
                text_pooled.clone(),
                ratio,
                sc.clone(),
                drop_text.clone(),
            )?;

            for &value in &logits {
                if !value.is_finite() {
                    bail!("Tessera returned non-finite logits");
                }
            }

            for sprite in 0..n {
                let conditional_offset = sprite * PIXELS * PALETTE_SIZE;
                let unconditional_offset = (sprite + n) * PIXELS * PALETTE_SIZE;
                let mut probabilities = vec![0.0f64; PIXELS * PALETTE_SIZE];
                let mut selected_probability = vec![0.0f64; PIXELS];
                let mut sampled = vec![0usize; PIXELS];

                for pixel in 0..PIXELS {
                    let row = pixel * PALETTE_SIZE;
                    let mut maximum = f64::NEG_INFINITY;
                    for color in 0..PALETTE_SIZE {
                        let at = row + color;
                        let cond = logits[conditional_offset + at] as f64;
                        let uncond = logits[unconditional_offset + at] as f64;
                        let guided = uncond + options.guidance as f64 * (cond - uncond);
                        probabilities[at] = guided;
                        maximum = maximum.max(guided);
                    }
                    let mut sum = 0.0f64;
                    for color in 0..PALETTE_SIZE {
                        let probability = (probabilities[row + color] - maximum).exp();
                        probabilities[row + color] = probability;
                        sum += probability;
                    }
                    let mut threshold = rng.next_f64() * sum;
                    let mut chosen = PALETTE_SIZE - 1;
                    for color in 0..PALETTE_SIZE {
                        threshold -= probabilities[row + color];
                        if threshold <= 0.0 {
                            chosen = color;
                            break;
                        }
                    }
                    for color in 0..PALETTE_SIZE {
                        probabilities[row + color] /= sum;
                    }
                    sampled[pixel] = chosen;
                    selected_probability[pixel] = probabilities[row + chosen];
                }

                let mask_start = sprite * PIXELS;
                let n_masked = masked[mask_start..mask_start + PIXELS]
                    .iter()
                    .filter(|v| **v)
                    .count();
                let remaining = if step + 1 == options.steps {
                    0
                } else {
                    (PIXELS as f64 * (std::f64::consts::FRAC_PI_2 * fraction).cos()).floor()
                        as usize
                };
                let n_commit = n_masked.saturating_sub(remaining).max(1).min(n_masked);
                let mut scores = vec![f64::NEG_INFINITY; PIXELS];
                for pixel in 0..PIXELS {
                    let uniform = rng.next_f64().clamp(1e-10, 1.0 - 1e-10);
                    let gumbel = -(-uniform.ln()).ln();
                    scores[pixel] = selected_probability[pixel].max(1e-12).ln()
                        + CHOICE_TEMPERATURE * (1.0 - fraction) * gumbel;
                }

                let mut order = Vec::with_capacity(n_masked);
                for pixel in 0..PIXELS {
                    if !masked[mask_start + pixel] {
                        continue;
                    }
                    let certain = selected_probability[pixel] >= NMS_THRESHOLD;
                    let mut eligible = certain;
                    if !certain {
                        let row = pixel / GRID;
                        let column = pixel % GRID;
                        let mut local_max = f64::NEG_INFINITY;
                        for dr in -1isize..=1 {
                            for dc in -1isize..=1 {
                                let rr = row as isize + dr;
                                let cc = column as isize + dc;
                                if rr < 0 || rr >= GRID as isize || cc < 0 || cc >= GRID as isize {
                                    continue;
                                }
                                let neighbor = rr as usize * GRID + cc as usize;
                                if masked[mask_start + neighbor]
                                    && selected_probability[neighbor] < NMS_THRESHOLD
                                {
                                    local_max = local_max.max(scores[neighbor]);
                                }
                            }
                        }
                        eligible = scores[pixel] >= local_max;
                    }
                    let priority = scores[pixel] + if eligible { 10_000.0 } else { 0.0 };
                    order.push((priority, pixel));
                }
                order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for &(_, pixel) in order.iter().take(n_commit) {
                    x[mask_start + pixel] = sampled[pixel] as i64;
                    masked[mask_start + pixel] = false;
                }

                let sc_offset = sprite * PIXELS * PALETTE_SIZE;
                for i in 0..PIXELS * PALETTE_SIZE {
                    let probability = probabilities[i] as f32;
                    sc[sc_offset + i] = probability;
                    sc[(sprite + n) * PIXELS * PALETTE_SIZE + i] = probability;
                }
            }
        }

        Ok(x.chunks_exact(PIXELS)
            .map(|sprite| sprite.iter().map(|token| *token as u16).collect())
            .collect())
    }

    #[cfg(feature = "cuda")]
    fn sample_cuda(
        &self,
        states: &Tensor,
        pooled: &Tensor,
        options: &GenerateOptions,
    ) -> Result<Vec<Vec<u16>>> {
        let n = options.count;
        let b2 = n * 2;
        let x_count = n * PIXELS;
        let sc_count = b2 * PIXELS * PALETTE_SIZE;
        // The last three regions are sampler scratch space. Keeping them in the
        // Candle tensor lets the fused CUDA step avoid host transfers between
        // denoising iterations.
        let state_len = x_count + sc_count + n * PIXELS * 3;
        let mut initial_state = vec![0.0f32; state_len];
        initial_state[..x_count].fill(MASK as f32);
        let mut state = Tensor::from_vec(initial_state, (state_len,), &self.device)?;

        let text_states = states.to_device(&self.device)?;
        let text_pooled = pooled.to_device(&self.device)?;
        let text_states = Tensor::cat(&vec![text_states; b2], 0)?;
        let text_pooled = Tensor::cat(&vec![text_pooled; b2], 0)?;
        let drop_text = Tensor::from_vec(
            (0..b2).map(|row| u8::from(row >= n)).collect::<Vec<_>>(),
            b2,
            &self.device,
        )?;

        let mut masked_count = PIXELS;
        for step in 0..options.steps {
            let fraction = (step + 1) as f64 / options.steps as f64;
            let x = state.narrow(0, 0, x_count)?.reshape((n, PIXELS))?;
            let x2 = Tensor::cat(&[x.clone(), x], 0)?.to_dtype(candle_core::DType::I64)?;
            let sc = state
                .narrow(0, x_count, sc_count)?
                .reshape((b2, PIXELS, PALETTE_SIZE))?;
            let ratio = vec![masked_count as f32 / PIXELS as f32; b2];
            let mask_ratio = Tensor::from_vec(ratio, b2, &self.device)?;
            let logits = self.run_denoiser_cuda(
                b2,
                x2,
                text_states.clone(),
                text_pooled.clone(),
                mask_ratio,
                sc,
                drop_text.clone(),
            )?;

            let remaining = if step + 1 == options.steps {
                0
            } else {
                (PIXELS as f64 * (std::f64::consts::FRAC_PI_2 * fraction).cos()).floor() as usize
            };
            let n_commit = masked_count
                .saturating_sub(remaining)
                .max(1)
                .min(masked_count);
            let logits = logits
                .to_dtype(candle_core::DType::F32)?
                .flatten_all()?
                .contiguous()?;
            state = logits.apply_op2_no_bwd(
                &state,
                &CudaSamplerStep {
                    sprites: n,
                    n_commit,
                    guidance: options.guidance,
                    fraction: fraction as f32,
                    seed: options.seed,
                    draw_base: (step * n * 2 * PIXELS) as u64,
                    state_len,
                },
            )?;
            masked_count -= n_commit;
        }

        // Candle reads back the backing allocation of a view. Compact this
        // prefix first so the self-conditioning and scratch buffers stay on GPU.
        let final_tokens = state
            .narrow(0, 0, x_count)?
            .force_contiguous()?
            .to_vec1::<f32>()?;
        Ok(final_tokens
            .chunks_exact(PIXELS)
            .map(|sprite| sprite.iter().map(|token| *token as u16).collect())
            .collect())
    }

    fn run_denoiser(
        &self,
        batch: usize,
        x: Vec<i64>,
        text_states: Vec<f32>,
        text_pooled: Vec<f32>,
        mask_ratio: Vec<f32>,
        sc_probs: Vec<f32>,
        drop_text: Vec<bool>,
    ) -> Result<Vec<f32>> {
        #[cfg(feature = "cuda")]
        if matches!(&self.device, Device::Cuda(_)) {
            let logits = self.run_denoiser_cuda(
                batch,
                Tensor::from_vec(x, (batch, PIXELS), &self.device)?,
                Tensor::from_vec(text_states, (batch, TEXT_LEN, TEXT_DIM), &self.device)?,
                Tensor::from_vec(text_pooled, (batch, TEXT_DIM), &self.device)?,
                Tensor::from_vec(mask_ratio, batch, &self.device)?,
                Tensor::from_vec(sc_probs, (batch, PIXELS, PALETTE_SIZE), &self.device)?,
                Tensor::from_vec(
                    drop_text
                        .iter()
                        .map(|value| u8::from(*value))
                        .collect::<Vec<_>>(),
                    batch,
                    &self.device,
                )?,
            )?;
            return Ok(logits
                .to_dtype(candle_core::DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?);
        }
        let inputs = HashMap::from([
            (
                "x".to_owned(),
                Tensor::from_vec(x, (batch, PIXELS), &self.device)?,
            ),
            (
                "text_states".to_owned(),
                Tensor::from_vec(text_states, (batch, TEXT_LEN, TEXT_DIM), &self.device)?,
            ),
            (
                "text_pooled".to_owned(),
                Tensor::from_vec(text_pooled, (batch, TEXT_DIM), &self.device)?,
            ),
            (
                "mask_ratio".to_owned(),
                Tensor::from_vec(mask_ratio, batch, &self.device)?,
            ),
            (
                "sc_probs".to_owned(),
                Tensor::from_vec(sc_probs, (batch, PIXELS, PALETTE_SIZE), &self.device)?,
            ),
            (
                "drop_text".to_owned(),
                Tensor::from_vec(
                    drop_text.iter().map(|v| u8::from(*v)).collect::<Vec<_>>(),
                    batch,
                    &self.device,
                )?,
            ),
        ]);
        let model = self
            .denoiser
            .lock()
            .map_err(|_| anyhow::anyhow!("denoiser lock poisoned"))?;
        let outputs = model
            .run(inputs)
            .context("running Tessera denoiser with Candle")?;
        let logits = outputs
            .get("logits")
            .context("Tessera denoiser returned no logits")?
            .flatten_all()?
            .to_vec1::<f32>()?;
        if logits.len() != batch * PIXELS * PALETTE_SIZE {
            bail!("Tessera denoiser output has an unexpected shape");
        }
        Ok(logits)
    }

    #[cfg(feature = "cuda")]
    fn run_denoiser_cuda(
        &self,
        batch: usize,
        x: Tensor,
        text_states: Tensor,
        text_pooled: Tensor,
        mask_ratio: Tensor,
        sc_probs: Tensor,
        drop_text: Tensor,
    ) -> Result<Tensor> {
        let inputs = HashMap::from([
            ("x".to_owned(), x),
            ("text_states".to_owned(), text_states),
            ("text_pooled".to_owned(), text_pooled),
            ("mask_ratio".to_owned(), mask_ratio),
            ("sc_probs".to_owned(), sc_probs),
            ("drop_text".to_owned(), drop_text),
        ]);
        let model = self
            .denoiser
            .lock()
            .map_err(|_| anyhow::anyhow!("denoiser lock poisoned"))?;
        let outputs = model
            .run(inputs)
            .context("running Tessera denoiser with Candle CUDA")?;
        let logits = outputs
            .get("logits")
            .context("Tessera denoiser returned no logits")?;
        let dims = logits.dims();
        if dims != [batch, PIXELS, PALETTE_SIZE] {
            bail!("Tessera denoiser output has an unexpected shape: {dims:?}");
        }
        Ok(logits.clone())
    }
}

#[cfg(feature = "cuda")]
struct CudaSamplerStep {
    sprites: usize,
    n_commit: usize,
    guidance: f32,
    fraction: f32,
    seed: u32,
    draw_base: u64,
    state_len: usize,
}

#[cfg(feature = "cuda")]
struct CudaDepthwiseConv2d;

#[cfg(feature = "cuda")]
struct CudaDepthwiseConv2dOp {
    batch: usize,
    channels: usize,
    input_height: usize,
    input_width: usize,
    output_height: usize,
    output_width: usize,
    kernel_height: usize,
    kernel_width: usize,
    stride: [usize; 2],
    pad_begin: [usize; 2],
    dilation: [usize; 2],
}

#[cfg(feature = "cuda")]
impl candle_onnx::DepthwiseConv2d for CudaDepthwiseConv2d {
    fn eval(
        &self,
        xs: &Tensor,
        ws: &Tensor,
        bias: Option<&Tensor>,
        stride: [usize; 2],
        pad_begin: [usize; 2],
        pad_end: [usize; 2],
        dilation: [usize; 2],
    ) -> candle_core::Result<Option<Tensor>> {
        if !matches!(xs.device(), Device::Cuda(_))
            || xs.dtype() != DType::F32
            || ws.dtype() != DType::F32
            || stride.contains(&0)
            || dilation.contains(&0)
        {
            return Ok(None);
        }
        let [batch, channels, input_height, input_width]: [usize; 4] =
            xs.dims().try_into().map_err(|_| {
                candle_core::Error::Msg("depthwise conv input must have shape [B,C,H,W]".into())
            })?;
        let [
            weight_channels,
            weight_input_channels,
            kernel_height,
            kernel_width,
        ]: [usize; 4] = ws.dims().try_into().map_err(|_| {
            candle_core::Error::Msg("depthwise conv weights must have shape [C,1,KH,KW]".into())
        })?;
        if channels != weight_channels
            || weight_input_channels != 1
            || kernel_height == 0
            || kernel_width == 0
        {
            return Ok(None);
        }
        let output_dim = |input: usize,
                          pad_begin: usize,
                          pad_end: usize,
                          kernel: usize,
                          stride: usize,
                          dilation: usize| {
            let effective_kernel = (kernel - 1)
                .checked_mul(dilation)
                .and_then(|value| value.checked_add(1))
                .ok_or_else(|| {
                    candle_core::Error::Msg("depthwise conv kernel size overflow".into())
                })?;
            let padded_len = input
                .checked_add(pad_begin)
                .and_then(|value| value.checked_add(pad_end))
                .ok_or_else(|| candle_core::Error::Msg("depthwise conv padding overflow".into()))?;
            if padded_len < effective_kernel {
                return Err(candle_core::Error::Msg(
                    "depthwise conv kernel is larger than padded input".into(),
                ));
            }
            Ok::<usize, candle_core::Error>((padded_len - effective_kernel) / stride + 1)
        };
        let output_height = output_dim(
            input_height,
            pad_begin[0],
            pad_end[0],
            kernel_height,
            stride[0],
            dilation[0],
        )?;
        let output_width = output_dim(
            input_width,
            pad_begin[1],
            pad_end[1],
            kernel_width,
            stride[1],
            dilation[1],
        )?;
        let xs = xs.contiguous()?;
        let ws = ws.contiguous()?;
        let bias = match bias {
            Some(bias) if bias.dtype() == DType::F32 && bias.dims() == [channels] => {
                bias.contiguous()?
            }
            Some(_) => return Ok(None),
            None => Tensor::zeros(channels, DType::F32, xs.device())?,
        };
        let op = CudaDepthwiseConv2dOp {
            batch,
            channels,
            input_height,
            input_width,
            output_height,
            output_width,
            kernel_height,
            kernel_width,
            stride,
            pad_begin,
            dilation,
        };
        xs.apply_op3_no_bwd(&ws, &bias, &op).map(Some)
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn slackmoji_depthwise_conv2d_cuda(
        input: *const f32,
        weights: *const f32,
        bias: *const f32,
        output: *mut f32,
        batch: i32,
        channels: i32,
        input_height: i32,
        input_width: i32,
        output_height: i32,
        output_width: i32,
        kernel_height: i32,
        kernel_width: i32,
        stride_height: i32,
        stride_width: i32,
        pad_top: i32,
        pad_left: i32,
        dilation_height: i32,
        dilation_width: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}

#[cfg(feature = "cuda")]
impl CustomOp3 for CudaDepthwiseConv2dOp {
    fn name(&self) -> &'static str {
        "slackmoji-fused-depthwise-conv2d"
    }

    fn cpu_fwd(
        &self,
        _input: &CpuStorage,
        _input_layout: &Layout,
        _weights: &CpuStorage,
        _weights_layout: &Layout,
        _bias: &CpuStorage,
        _bias_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        Err(candle_core::Error::Msg(
            "the fused depthwise Conv2D requires CUDA tensors".into(),
        ))
    }

    fn cuda_fwd(
        &self,
        input: &CudaStorage,
        input_layout: &Layout,
        weights: &CudaStorage,
        weights_layout: &Layout,
        bias: &CudaStorage,
        bias_layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        use candle_core::cuda::cudarc::driver::{DevicePtr, DevicePtrMut};

        if !input_layout.is_contiguous()
            || !weights_layout.is_contiguous()
            || !bias_layout.is_contiguous()
            || input_layout.shape().dims()
                != [
                    self.batch,
                    self.channels,
                    self.input_height,
                    self.input_width,
                ]
            || weights_layout.shape().dims()
                != [self.channels, 1, self.kernel_height, self.kernel_width]
            || bias_layout.shape().dims() != [self.channels]
        {
            return Err(candle_core::Error::Msg(
                "fused depthwise Conv2D received unexpected input layouts".into(),
            ));
        }
        let device = &input.device;
        let stream = device.cuda_stream();
        let input = input.as_cuda_slice::<f32>()?;
        let weights = weights.as_cuda_slice::<f32>()?;
        let bias = bias.as_cuda_slice::<f32>()?;
        let output_size = self.batch * self.channels * self.output_height * self.output_width;
        let mut output = unsafe { device.alloc::<f32>(output_size)? };
        let (input_ptr, _input_guard) = input.device_ptr(&stream);
        let (weights_ptr, _weights_guard) = weights.device_ptr(&stream);
        let (bias_ptr, _bias_guard) = bias.device_ptr(&stream);
        let (output_ptr, _output_guard) = output.device_ptr_mut(&stream);
        let status = unsafe {
            slackmoji_depthwise_conv2d_cuda(
                input_ptr as usize as *const f32,
                weights_ptr as usize as *const f32,
                bias_ptr as usize as *const f32,
                output_ptr as usize as *mut f32,
                self.batch as i32,
                self.channels as i32,
                self.input_height as i32,
                self.input_width as i32,
                self.output_height as i32,
                self.output_width as i32,
                self.kernel_height as i32,
                self.kernel_width as i32,
                self.stride[0] as i32,
                self.stride[1] as i32,
                self.pad_begin[0] as i32,
                self.pad_begin[1] as i32,
                self.dilation[0] as i32,
                self.dilation[1] as i32,
                stream.cu_stream() as *mut std::ffi::c_void,
            )
        };
        drop(_input_guard);
        drop(_weights_guard);
        drop(_bias_guard);
        drop(_output_guard);
        if status != 0 {
            return Err(candle_core::Error::Msg(format!(
                "fused depthwise Conv2D launch failed with CUDA status {status}"
            )));
        }
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            Shape::from(vec![
                self.batch,
                self.channels,
                self.output_height,
                self.output_width,
            ]),
        ))
    }
}

#[cfg(feature = "cuda")]
struct CudaSilu;

#[cfg(feature = "cuda")]
struct CudaSiluOp {
    dims: Vec<usize>,
    elements: usize,
}

#[cfg(feature = "cuda")]
impl candle_onnx::Silu for CudaSilu {
    fn eval(&self, xs: &Tensor) -> candle_core::Result<Option<Tensor>> {
        if !matches!(xs.device(), Device::Cuda(_)) || xs.dtype() != DType::F32 {
            return Ok(None);
        }
        let op = CudaSiluOp {
            dims: xs.dims().to_vec(),
            elements: xs.elem_count(),
        };
        xs.contiguous()?.apply_op1_no_bwd(&op).map(Some)
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn slackmoji_silu_cuda(
        input: *const f32,
        output: *mut f32,
        elements: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}

#[cfg(feature = "cuda")]
impl CustomOp1 for CudaSiluOp {
    fn name(&self) -> &'static str {
        "slackmoji-fused-silu"
    }

    fn cpu_fwd(
        &self,
        _storage: &CpuStorage,
        _layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        Err(candle_core::Error::Msg(
            "the fused SiLU requires CUDA tensors".into(),
        ))
    }

    fn cuda_fwd(
        &self,
        input: &CudaStorage,
        input_layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        use candle_core::cuda::cudarc::driver::{DevicePtr, DevicePtrMut};

        if !input_layout.is_contiguous()
            || input_layout.shape().dims() != self.dims
            || input_layout.shape().elem_count() != self.elements
        {
            return Err(candle_core::Error::Msg(
                "fused SiLU received an unexpected input layout".into(),
            ));
        }
        let device = &input.device;
        let stream = device.cuda_stream();
        let input = input.as_cuda_slice::<f32>()?;
        let mut output = unsafe { device.alloc::<f32>(self.elements)? };
        let (input_ptr, _input_guard) = input.device_ptr(&stream);
        let (output_ptr, _output_guard) = output.device_ptr_mut(&stream);
        let input_ptr =
            input_ptr as usize + input_layout.start_offset() * std::mem::size_of::<f32>();
        let status = unsafe {
            slackmoji_silu_cuda(
                input_ptr as *const f32,
                output_ptr as usize as *mut f32,
                self.elements as i32,
                stream.cu_stream() as *mut std::ffi::c_void,
            )
        };
        drop(_input_guard);
        drop(_output_guard);
        if status != 0 {
            return Err(candle_core::Error::Msg(format!(
                "fused SiLU launch failed with CUDA status {status}"
            )));
        }
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            Shape::from(self.dims.clone()),
        ))
    }
}

#[cfg(feature = "cuda")]
struct CudaClipGather;

#[cfg(feature = "cuda")]
struct CudaClipGatherOp {
    input_dims: Vec<usize>,
    index_dims: Vec<usize>,
    columns: usize,
}

#[cfg(feature = "cuda")]
impl candle_onnx::Gather for CudaClipGather {
    fn eval(
        &self,
        xs: &Tensor,
        indices: &Tensor,
        axis: usize,
    ) -> candle_core::Result<Option<Tensor>> {
        // The exported CLIP pooling graph gathers one EOS row from its
        // flattened [sequence, hidden] output. Keep this exact case on-device;
        // Candle 0.11's generic CUDA index_select fails for it.
        if !matches!(xs.device(), Device::Cuda(_))
            || xs.dtype() != DType::F32
            || indices.dtype() != DType::I64
            || axis != 0
            || xs.rank() != 2
            || indices.rank() != 1
            || indices.dims()[0] != 1
        {
            return Ok(None);
        }
        let columns = xs.dims()[1];
        if columns == 0 {
            return Ok(None);
        }
        let op = CudaClipGatherOp {
            input_dims: xs.dims().to_vec(),
            index_dims: indices.dims().to_vec(),
            columns,
        };
        xs.contiguous()?
            .apply_op2_no_bwd(&indices.contiguous()?, &op)
            .map(Some)
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn slackmoji_clip_pool_gather_cuda(
        input: *const f32,
        indices: *const i64,
        output: *mut f32,
        sequence: i32,
        columns: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}

#[cfg(feature = "cuda")]
impl CustomOp2 for CudaClipGatherOp {
    fn name(&self) -> &'static str {
        "slackmoji-clip-pool-row-gather"
    }

    fn cpu_fwd(
        &self,
        _input: &CpuStorage,
        _input_layout: &Layout,
        _indices: &CpuStorage,
        _indices_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        Err(candle_core::Error::Msg(
            "the fused CLIP pooling gather requires CUDA tensors".into(),
        ))
    }

    fn cuda_fwd(
        &self,
        input: &CudaStorage,
        input_layout: &Layout,
        indices: &CudaStorage,
        indices_layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        use candle_core::cuda::cudarc::driver::{DevicePtr, DevicePtrMut};

        if !input_layout.is_contiguous()
            || !indices_layout.is_contiguous()
            || input_layout.shape().dims() != self.input_dims
            || indices_layout.shape().dims() != self.index_dims
        {
            return Err(candle_core::Error::Msg(
                "fused CLIP pooling gather received unexpected layouts".into(),
            ));
        }
        let sequence = self.input_dims[0];
        let device = &input.device;
        let stream = device.cuda_stream();
        let input = input.as_cuda_slice::<f32>()?;
        let indices = indices.as_cuda_slice::<i64>()?;
        let mut output = unsafe { device.alloc::<f32>(self.columns)? };
        let (input_ptr, _input_guard) = input.device_ptr(&stream);
        let (indices_ptr, _indices_guard) = indices.device_ptr(&stream);
        let (output_ptr, _output_guard) = output.device_ptr_mut(&stream);
        let input_ptr =
            input_ptr as usize + input_layout.start_offset() * std::mem::size_of::<f32>();
        let indices_ptr =
            indices_ptr as usize + indices_layout.start_offset() * std::mem::size_of::<i64>();
        let status = unsafe {
            slackmoji_clip_pool_gather_cuda(
                input_ptr as *const f32,
                indices_ptr as *const i64,
                output_ptr as usize as *mut f32,
                sequence as i32,
                self.columns as i32,
                stream.cu_stream() as *mut std::ffi::c_void,
            )
        };
        drop(_input_guard);
        drop(_indices_guard);
        drop(_output_guard);
        if status != 0 {
            return Err(candle_core::Error::Msg(format!(
                "fused CLIP pooling gather launch failed with CUDA status {status}"
            )));
        }
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            Shape::from((1, self.columns)),
        ))
    }
}

#[cfg(feature = "cuda")]
struct CudaRmsNorm;

#[cfg(feature = "cuda")]
fn cuda_broadcast_strides(output_dims: &[usize], input_dims: &[usize]) -> Option<[i32; 4]> {
    let rank = output_dims.len();
    if rank == 0 || rank > 4 || input_dims.len() > rank {
        return None;
    }
    let mut contiguous = vec![1usize; input_dims.len()];
    let mut stride = 1usize;
    for index in (0..input_dims.len()).rev() {
        contiguous[index] = stride;
        stride = stride.checked_mul(input_dims[index])?;
    }
    let offset = rank - input_dims.len();
    let mut output = [0i32; 4];
    for output_axis in 0..rank {
        if output_axis < offset {
            continue;
        }
        let input_axis = output_axis - offset;
        let input_dim = input_dims[input_axis];
        if input_dim == 1 {
            output[output_axis] = 0;
        } else if input_dim == output_dims[output_axis] {
            output[output_axis] = i32::try_from(contiguous[input_axis]).ok()?;
        } else {
            return None;
        }
    }
    Some(output)
}

#[cfg(feature = "cuda")]
struct CudaRmsNormOp {
    dims: Vec<usize>,
    rows: usize,
    columns: usize,
    epsilon: f32,
    numerator: f32,
}

#[cfg(feature = "cuda")]
impl candle_onnx::RmsNorm for CudaRmsNorm {
    fn eval(
        &self,
        xs: &Tensor,
        scale: &Tensor,
        epsilon: f32,
        numerator: f32,
    ) -> candle_core::Result<Option<Tensor>> {
        if !matches!(xs.device(), Device::Cuda(_))
            || xs.dtype() != DType::F32
            || scale.dtype() != DType::F32
            || xs.rank() == 0
            || !epsilon.is_finite()
            || !numerator.is_finite()
        {
            return Ok(None);
        }
        let columns = *xs.dims().last().unwrap();
        if columns == 0 || scale.elem_count() != columns {
            return Ok(None);
        }
        let dims = xs.dims().to_vec();
        let rows = xs.elem_count() / columns;
        let xs = xs.contiguous()?;
        let scale = scale.contiguous()?;
        let op = CudaRmsNormOp {
            dims,
            rows,
            columns,
            epsilon,
            numerator,
        };
        xs.apply_op2_no_bwd(&scale, &op).map(Some)
    }

    fn eval_core(
        &self,
        xs: &Tensor,
        epsilon: f32,
        numerator: f32,
    ) -> candle_core::Result<Option<Tensor>> {
        if !matches!(xs.device(), Device::Cuda(_))
            || xs.dtype() != DType::F32
            || xs.rank() == 0
            || !epsilon.is_finite()
            || !numerator.is_finite()
        {
            return Ok(None);
        }
        let columns = *xs.dims().last().unwrap();
        if columns == 0 {
            return Ok(None);
        }
        let dims = xs.dims().to_vec();
        let rows = xs.elem_count() / columns;
        let op = CudaRmsNormCoreOp {
            dims,
            rows,
            columns,
            epsilon,
            numerator,
        };
        xs.contiguous()?.apply_op1_no_bwd(&op).map(Some)
    }

    fn eval_affine(
        &self,
        xs: &Tensor,
        scale: &Tensor,
        bias: &Tensor,
        epsilon: f32,
        numerator: f32,
    ) -> candle_core::Result<Option<Tensor>> {
        if !matches!(xs.device(), Device::Cuda(_))
            || xs.dtype() != DType::F32
            || scale.dtype() != DType::F32
            || bias.dtype() != DType::F32
            || xs.rank() == 0
            || !epsilon.is_finite()
            || !numerator.is_finite()
        {
            return Ok(None);
        }
        let dims = xs.dims();
        let rank = dims.len();
        if rank > 4 || dims[rank - 1] == 0 {
            return Ok(None);
        }
        let Some(scale_strides) = cuda_broadcast_strides(dims, scale.dims()) else {
            return Ok(None);
        };
        let Some(bias_strides) = cuda_broadcast_strides(dims, bias.dims()) else {
            return Ok(None);
        };
        let elements = xs.elem_count();
        let columns = dims[rank - 1];
        let op = CudaRmsNormAffineOp {
            dims: dims.to_vec(),
            scale_dims: scale.dims().to_vec(),
            bias_dims: bias.dims().to_vec(),
            padded_dims: [
                i32::try_from(dims.first().copied().unwrap_or(1)).unwrap_or(1),
                i32::try_from(dims.get(1).copied().unwrap_or(1)).unwrap_or(1),
                i32::try_from(dims.get(2).copied().unwrap_or(1)).unwrap_or(1),
                i32::try_from(dims.get(3).copied().unwrap_or(1)).unwrap_or(1),
            ],
            scale_strides,
            bias_strides,
            rank: rank as i32,
            rows: elements / columns,
            columns,
            epsilon,
            numerator,
        };
        xs.contiguous()?
            .apply_op3_no_bwd(&scale.contiguous()?, &bias.contiguous()?, &op)
            .map(Some)
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn slackmoji_rms_norm_cuda(
        input: *const f32,
        scale: *const f32,
        output: *mut f32,
        rows: i32,
        columns: i32,
        epsilon: f32,
        numerator: f32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    fn slackmoji_rms_norm_core_cuda(
        input: *const f32,
        output: *mut f32,
        rows: i32,
        columns: i32,
        epsilon: f32,
        numerator: f32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    fn slackmoji_rms_norm_affine_cuda(
        input: *const f32,
        scale: *const f32,
        bias: *const f32,
        output: *mut f32,
        rows: i32,
        columns: i32,
        rank: i32,
        dim0: i32,
        dim1: i32,
        dim2: i32,
        dim3: i32,
        scale_stride0: i32,
        scale_stride1: i32,
        scale_stride2: i32,
        scale_stride3: i32,
        bias_stride0: i32,
        bias_stride1: i32,
        bias_stride2: i32,
        bias_stride3: i32,
        epsilon: f32,
        numerator: f32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}

#[cfg(feature = "cuda")]
struct CudaRmsNormCoreOp {
    dims: Vec<usize>,
    rows: usize,
    columns: usize,
    epsilon: f32,
    numerator: f32,
}

#[cfg(feature = "cuda")]
impl CustomOp1 for CudaRmsNormCoreOp {
    fn name(&self) -> &'static str {
        "slackmoji-fused-rms-norm-core"
    }

    fn cpu_fwd(
        &self,
        _storage: &CpuStorage,
        _layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        Err(candle_core::Error::Msg(
            "the fused RMSNorm core requires CUDA tensors".into(),
        ))
    }

    fn cuda_fwd(
        &self,
        input: &CudaStorage,
        input_layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        use candle_core::cuda::cudarc::driver::{DevicePtr, DevicePtrMut};

        if !input_layout.is_contiguous()
            || input_layout.shape().dims() != self.dims
            || input_layout.shape().elem_count() != self.rows * self.columns
        {
            return Err(candle_core::Error::Msg(
                "fused RMSNorm core received an unexpected input layout".into(),
            ));
        }
        let device = &input.device;
        let stream = device.cuda_stream();
        let input = input.as_cuda_slice::<f32>()?;
        let mut output = unsafe { device.alloc::<f32>(self.rows * self.columns)? };
        let (input_ptr, _input_guard) = input.device_ptr(&stream);
        let (output_ptr, _output_guard) = output.device_ptr_mut(&stream);
        let input_ptr =
            input_ptr as usize + input_layout.start_offset() * std::mem::size_of::<f32>();
        let status = unsafe {
            slackmoji_rms_norm_core_cuda(
                input_ptr as *const f32,
                output_ptr as usize as *mut f32,
                self.rows as i32,
                self.columns as i32,
                self.epsilon,
                self.numerator,
                stream.cu_stream() as *mut std::ffi::c_void,
            )
        };
        drop(_input_guard);
        drop(_output_guard);
        if status != 0 {
            return Err(candle_core::Error::Msg(format!(
                "fused RMSNorm core launch failed with CUDA status {status}"
            )));
        }
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            Shape::from(self.dims.clone()),
        ))
    }
}

#[cfg(feature = "cuda")]
struct CudaRmsNormAffineOp {
    dims: Vec<usize>,
    padded_dims: [i32; 4],
    scale_dims: Vec<usize>,
    bias_dims: Vec<usize>,
    scale_strides: [i32; 4],
    bias_strides: [i32; 4],
    rank: i32,
    rows: usize,
    columns: usize,
    epsilon: f32,
    numerator: f32,
}

#[cfg(feature = "cuda")]
impl CustomOp3 for CudaRmsNormAffineOp {
    fn name(&self) -> &'static str {
        "slackmoji-fused-rms-norm-affine"
    }

    fn cpu_fwd(
        &self,
        _input: &CpuStorage,
        _input_layout: &Layout,
        _scale: &CpuStorage,
        _scale_layout: &Layout,
        _bias: &CpuStorage,
        _bias_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        Err(candle_core::Error::Msg(
            "the fused RMSNorm affine requires CUDA tensors".into(),
        ))
    }

    fn cuda_fwd(
        &self,
        input: &CudaStorage,
        input_layout: &Layout,
        scale: &CudaStorage,
        scale_layout: &Layout,
        bias: &CudaStorage,
        bias_layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        use candle_core::cuda::cudarc::driver::{DevicePtr, DevicePtrMut};

        if !input_layout.is_contiguous()
            || !scale_layout.is_contiguous()
            || !bias_layout.is_contiguous()
            || input_layout.shape().dims() != self.dims
            || scale_layout.shape().dims() != self.scale_dims
            || bias_layout.shape().dims() != self.bias_dims
            || input_layout.shape().elem_count() != self.rows * self.columns
        {
            return Err(candle_core::Error::Msg(
                "fused RMSNorm affine received unexpected input layouts".into(),
            ));
        }
        let device = &input.device;
        let stream = device.cuda_stream();
        let input = input.as_cuda_slice::<f32>()?;
        let scale = scale.as_cuda_slice::<f32>()?;
        let bias = bias.as_cuda_slice::<f32>()?;
        let mut output = unsafe { device.alloc::<f32>(self.rows * self.columns)? };
        let (input_ptr, _input_guard) = input.device_ptr(&stream);
        let (scale_ptr, _scale_guard) = scale.device_ptr(&stream);
        let (bias_ptr, _bias_guard) = bias.device_ptr(&stream);
        let (output_ptr, _output_guard) = output.device_ptr_mut(&stream);
        let input_ptr =
            input_ptr as usize + input_layout.start_offset() * std::mem::size_of::<f32>();
        let scale_ptr =
            scale_ptr as usize + scale_layout.start_offset() * std::mem::size_of::<f32>();
        let bias_ptr = bias_ptr as usize + bias_layout.start_offset() * std::mem::size_of::<f32>();
        let status = unsafe {
            slackmoji_rms_norm_affine_cuda(
                input_ptr as *const f32,
                scale_ptr as *const f32,
                bias_ptr as *const f32,
                output_ptr as usize as *mut f32,
                self.rows as i32,
                self.columns as i32,
                self.rank,
                self.padded_dims[0],
                self.padded_dims[1],
                self.padded_dims[2],
                self.padded_dims[3],
                self.scale_strides[0],
                self.scale_strides[1],
                self.scale_strides[2],
                self.scale_strides[3],
                self.bias_strides[0],
                self.bias_strides[1],
                self.bias_strides[2],
                self.bias_strides[3],
                self.epsilon,
                self.numerator,
                stream.cu_stream() as *mut std::ffi::c_void,
            )
        };
        drop(_input_guard);
        drop(_scale_guard);
        drop(_bias_guard);
        drop(_output_guard);
        if status != 0 {
            return Err(candle_core::Error::Msg(format!(
                "fused RMSNorm affine launch failed with CUDA status {status}"
            )));
        }
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            Shape::from(self.dims.clone()),
        ))
    }
}

#[cfg(feature = "cuda")]
impl CustomOp2 for CudaRmsNormOp {
    fn name(&self) -> &'static str {
        "slackmoji-fused-rms-norm"
    }

    fn cpu_fwd(
        &self,
        _input: &CpuStorage,
        _input_layout: &Layout,
        _scale: &CpuStorage,
        _scale_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        Err(candle_core::Error::Msg(
            "the fused RMSNorm requires CUDA tensors".into(),
        ))
    }

    fn cuda_fwd(
        &self,
        input: &CudaStorage,
        input_layout: &Layout,
        scale: &CudaStorage,
        scale_layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        use candle_core::cuda::cudarc::driver::{DevicePtr, DevicePtrMut};

        if !input_layout.is_contiguous()
            || !scale_layout.is_contiguous()
            || input_layout.shape().dims() != self.dims
            || scale_layout.shape().elem_count() != self.columns
        {
            return Err(candle_core::Error::Msg(
                "fused RMSNorm received unexpected input layouts".into(),
            ));
        }
        let device = &input.device;
        let stream = device.cuda_stream();
        let input = input.as_cuda_slice::<f32>()?;
        let scale = scale.as_cuda_slice::<f32>()?;
        let mut output = unsafe { device.alloc::<f32>(self.rows * self.columns)? };
        let (input_ptr, _input_guard) = input.device_ptr(&stream);
        let (scale_ptr, _scale_guard) = scale.device_ptr(&stream);
        let (output_ptr, _output_guard) = output.device_ptr_mut(&stream);
        let input_ptr =
            input_ptr as usize + input_layout.start_offset() * std::mem::size_of::<f32>();
        let scale_ptr =
            scale_ptr as usize + scale_layout.start_offset() * std::mem::size_of::<f32>();
        let status = unsafe {
            slackmoji_rms_norm_cuda(
                input_ptr as *const f32,
                scale_ptr as *const f32,
                output_ptr as usize as *mut f32,
                self.rows as i32,
                self.columns as i32,
                self.epsilon,
                self.numerator,
                stream.cu_stream() as *mut std::ffi::c_void,
            )
        };
        drop(_input_guard);
        drop(_scale_guard);
        drop(_output_guard);
        if status != 0 {
            return Err(candle_core::Error::Msg(format!(
                "fused RMSNorm launch failed with CUDA status {status}"
            )));
        }
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            Shape::from(self.dims.clone()),
        ))
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn slackmoji_sample_step_cuda(
        logits: *const f32,
        old_state: *const f32,
        next_state: *mut f32,
        sprites: i32,
        n_commit: i32,
        guidance: f32,
        fraction: f32,
        seed: u32,
        draw_base: u64,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}

#[cfg(feature = "cuda")]
impl CustomOp2 for CudaSamplerStep {
    fn name(&self) -> &'static str {
        "slackmoji-fused-cuda-sampler"
    }

    fn cpu_fwd(
        &self,
        _logits: &CpuStorage,
        _logits_layout: &Layout,
        _state: &CpuStorage,
        _state_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        Err(candle_core::Error::Msg(
            "the fused sampler requires CUDA tensors".into(),
        ))
    }

    fn cuda_fwd(
        &self,
        logits: &CudaStorage,
        logits_layout: &Layout,
        state: &CudaStorage,
        state_layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        use candle_core::cuda::cudarc::driver::{DevicePtr, DevicePtrMut};

        if !logits_layout.is_contiguous() || !state_layout.is_contiguous() {
            return Err(candle_core::Error::Msg(
                "fused sampler inputs must be contiguous".into(),
            ));
        }
        if state_layout.shape().elem_count() != self.state_len {
            return Err(candle_core::Error::Msg(format!(
                "fused sampler expected {} state values, got {}",
                self.state_len,
                state_layout.shape().elem_count()
            )));
        }

        let device = &state.device;
        let stream = device.cuda_stream();
        let logits_slice = logits.as_cuda_slice::<f32>()?;
        let state_slice = state.as_cuda_slice::<f32>()?;
        // The fused kernels write every element of this result tensor.
        let mut output = unsafe { device.alloc::<f32>(self.state_len)? };
        let (logits_ptr, _logits_guard) = logits_slice.device_ptr(&stream);
        let (state_ptr, _state_guard) = state_slice.device_ptr(&stream);
        let (output_ptr, _output_guard) = output.device_ptr_mut(&stream);
        let status = unsafe {
            slackmoji_sample_step_cuda(
                logits_ptr as usize as *const f32,
                state_ptr as usize as *const f32,
                output_ptr as usize as *mut f32,
                self.sprites as i32,
                self.n_commit as i32,
                self.guidance,
                self.fraction,
                self.seed,
                self.draw_base,
                stream.cu_stream() as *mut std::ffi::c_void,
            )
        };
        drop(_logits_guard);
        drop(_state_guard);
        drop(_output_guard);
        if status != 0 {
            return Err(candle_core::Error::Msg(format!(
                "fused CUDA sampler launch failed with CUDA status {status}"
            )));
        }
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            Shape::from((self.state_len,)),
        ))
    }
}

fn load_models(config: &Config) -> Result<(Device, Device, CandleGraph, CandleGraph)> {
    let want_cuda = matches!(config.device.as_str(), "auto" | "cuda");
    if !matches!(config.device.as_str(), "auto" | "cpu" | "cuda") {
        bail!("device must be cpu, cuda, or auto");
    }
    if want_cuda {
        #[cfg(feature = "cuda")]
        {
            match Device::new_cuda(0) {
                Ok(device) => {
                    let loaded = (|| {
                        let text = CandleGraph::load(
                            &download::candle_model_file(&config.model_dir, "clip_text_w8"),
                            &device,
                        )?;
                        let den = CandleGraph::load(
                            &download::candle_f16_matmul_model_file(
                                &config.model_dir,
                                "tessera_w8",
                            ),
                            &device,
                        )?;
                        Ok::<_, anyhow::Error>((device.clone(), device, text, den))
                    })();
                    match loaded {
                        Ok(models) => return Ok(models),
                        Err(error) if config.device == "cuda" => return Err(error),
                        Err(_) => {}
                    }
                }
                Err(error) if config.device == "cuda" => {
                    return Err(error).context("requested CUDA device is unavailable");
                }
                Err(_) => {}
            }
        }
        #[cfg(not(feature = "cuda"))]
        if config.device == "cuda" {
            bail!("this binary was built without the cuda feature");
        }
    }
    let device = Device::Cpu;
    let text = CandleGraph::load(
        &download::candle_model_file(&config.model_dir, "clip_text_w8"),
        &device,
    )
    .context("loading Tessera CLIP text encoder on CPU")?;
    let den = CandleGraph::load(
        &download::candle_model_file(&config.model_dir, "tessera_w8"),
        &device,
    )
    .context("loading Tessera denoiser on CPU")?;
    Ok((device.clone(), device, text, den))
}

fn validate(prompt: &str, options: &GenerateOptions) -> Result<()> {
    if prompt.trim().is_empty() {
        bail!("prompt must not be empty");
    }
    if prompt.chars().count() > MAX_PROMPT_CHARS {
        bail!("prompt is longer than {MAX_PROMPT_CHARS} characters");
    }
    if !(1..=8).contains(&options.count) {
        bail!("count must be between 1 and 8");
    }
    if !(1..=32).contains(&options.steps) {
        bail!("steps must be between 1 and 32");
    }
    if !options.guidance.is_finite() || !(0.0..=20.0).contains(&options.guidance) {
        bail!("guidance must be finite and between 0 and 20");
    }
    if !(16..=512).contains(&options.size) {
        bail!("size must be between 16 and 512 pixels");
    }
    Ok(())
}

fn expand_palette(tokens: &[u16], palette: &[[u8; 4]], size: u32) -> Result<Vec<u8>> {
    #[cfg(feature = "cuda")]
    {
        let size = size as usize;
        let mut rgba = Vec::with_capacity(size * size * 4);
        // Sampling has already copied the token IDs to host. Expand them here
        // with the same source coordinates as the previous CUDA kernel.
        for y in 0..size {
            let row_start = (y * GRID / size) * GRID;
            for x in 0..size {
                let token = tokens[row_start + x * GRID / size];
                rgba.extend_from_slice(&palette[usize::from(token)]);
            }
        }
        Ok(rgba)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let base = tokens
            .iter()
            .flat_map(|token| palette[usize::from(*token)])
            .collect::<Vec<_>>();
        let image = RgbaImage::from_raw(GRID as u32, GRID as u32, base)
            .context("assembling 16x16 palette image")?;
        Ok(image::imageops::resize(&image, size, size, FilterType::Nearest).into_raw())
    }
}

struct Mulberry32(u32);

impl Mulberry32 {
    fn new(seed: u32) -> Self {
        Self(seed)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x6d2b79f5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        t ^ (t >> 14)
    }

    fn next_f64(&mut self) -> f64 {
        f64::from(self.next_u32()) / 4_294_967_296.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mulberry32_is_deterministic_for_a_seed() {
        let mut first = Mulberry32::new(7);
        let mut second = Mulberry32::new(7);
        for _ in 0..32 {
            assert_eq!(first.next_u32(), second.next_u32());
        }
    }

    #[test]
    fn validation_rejects_bad_requests() {
        assert!(validate("  ", &GenerateOptions::default()).is_err());
        assert!(
            validate(
                "sprite",
                &GenerateOptions {
                    count: 0,
                    ..GenerateOptions::default()
                }
            )
            .is_err()
        );
        assert!(
            validate(
                "sprite",
                &GenerateOptions {
                    steps: 33,
                    ..GenerateOptions::default()
                }
            )
            .is_err()
        );
    }

    #[test]
    fn range_derived_from_shape_remains_host_routed() {
        use candle_onnx::onnx::{
            AttributeProto, GraphProto, NodeProto, TensorProto, attribute_proto::AttributeType,
        };

        let mut gather = NodeProto {
            name: "shape_dim".into(),
            op_type: "Gather".into(),
            input: vec!["shape".into(), "index_zero".into()],
            output: vec!["shape_scalar".into()],
            ..Default::default()
        };
        gather.attribute.push(AttributeProto {
            name: "axis".into(),
            r#type: AttributeType::Int as i32,
            i: 0,
            ..Default::default()
        });
        let graph = GraphProto {
            initializer: vec![
                TensorProto {
                    name: "index_zero".into(),
                    dims: vec![1],
                    data_type: DataType::Int64 as i32,
                    int64_data: vec![0],
                    ..Default::default()
                },
                TensorProto {
                    name: "range_start".into(),
                    dims: vec![1],
                    data_type: DataType::Int64 as i32,
                    int64_data: vec![0],
                    ..Default::default()
                },
                TensorProto {
                    name: "range_step".into(),
                    dims: vec![1],
                    data_type: DataType::Int64 as i32,
                    int64_data: vec![1],
                    ..Default::default()
                },
            ],
            node: vec![
                NodeProto {
                    name: "shape".into(),
                    op_type: "Shape".into(),
                    input: vec!["data".into()],
                    output: vec!["shape".into()],
                    ..Default::default()
                },
                gather,
                NodeProto {
                    name: "range".into(),
                    op_type: "Range".into(),
                    input: vec![
                        "range_start".into(),
                        "shape_scalar".into(),
                        "range_step".into(),
                    ],
                    output: vec!["range_values".into()],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        let (_, _, host_shape_values) = shape_metadata_values(&graph);
        assert!(host_shape_values.contains("shape_scalar"));
        assert!(host_shape_values.contains("range_values"));
    }

    #[test]
    fn shape_cache_key_is_order_independent_and_shape_sensitive() {
        let first = HashMap::from([
            (
                "x".to_owned(),
                Tensor::zeros((2, 3), candle_core::DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "y".to_owned(),
                Tensor::zeros((4,), candle_core::DType::I64, &Device::Cpu).unwrap(),
            ),
        ]);
        let reordered = HashMap::from([
            (
                "y".to_owned(),
                Tensor::zeros((4,), candle_core::DType::I64, &Device::Cpu).unwrap(),
            ),
            (
                "x".to_owned(),
                Tensor::zeros((2, 3), candle_core::DType::F32, &Device::Cpu).unwrap(),
            ),
        ]);
        assert_eq!(shape_cache_key(&first), shape_cache_key(&reordered));

        let changed = HashMap::from([
            (
                "x".to_owned(),
                Tensor::zeros((3, 2), candle_core::DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "y".to_owned(),
                Tensor::zeros((4,), candle_core::DType::I64, &Device::Cpu).unwrap(),
            ),
        ]);
        assert_ne!(shape_cache_key(&first), shape_cache_key(&changed));
    }

    #[test]
    fn shape_cache_excludes_data_dependent_gather_indices() {
        use candle_onnx::onnx::{GraphProto, NodeProto, TensorProto, ValueInfoProto};

        let graph = GraphProto {
            input: vec![ValueInfoProto {
                name: "model_input".into(),
                ..Default::default()
            }],
            initializer: vec![TensorProto {
                name: "index_zero".into(),
                dims: vec![1],
                data_type: DataType::Int64 as i32,
                int64_data: vec![0],
                ..Default::default()
            }],
            node: vec![
                NodeProto {
                    name: "shape".into(),
                    op_type: "Shape".into(),
                    input: vec!["model_input".into()],
                    output: vec!["shape".into()],
                    ..Default::default()
                },
                NodeProto {
                    name: "static_gather".into(),
                    op_type: "Gather".into(),
                    input: vec!["shape".into(), "index_zero".into()],
                    output: vec!["shape_dim".into()],
                    ..Default::default()
                },
                NodeProto {
                    name: "dynamic_index".into(),
                    op_type: "ArgMax".into(),
                    input: vec!["model_values".into()],
                    output: vec!["dynamic_index".into()],
                    ..Default::default()
                },
                NodeProto {
                    name: "dynamic_gather".into(),
                    op_type: "Gather".into(),
                    input: vec!["shape".into(), "dynamic_index".into()],
                    output: vec!["dynamic_gather_output".into()],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        let cacheable = shape_cacheable_values(&graph);
        assert!(cacheable.contains("shape"));
        assert!(cacheable.contains("shape_dim"));
        assert!(!cacheable.contains("dynamic_index"));
        assert!(!cacheable.contains("dynamic_gather_output"));
    }

    #[test]
    fn seeded_shape_outputs_skip_their_producer_node() {
        use candle_onnx::onnx::{GraphProto, ModelProto, NodeProto, ValueInfoProto};

        let model = ModelProto {
            graph: Some(GraphProto {
                node: vec![NodeProto {
                    name: "should_be_skipped".into(),
                    op_type: "UnsupportedForThisRegression".into(),
                    output: vec!["cached_shape".into(), "cached_control".into()],
                    ..Default::default()
                }],
                output: vec![
                    ValueInfoProto {
                        name: "cached_shape".into(),
                        ..Default::default()
                    },
                    ValueInfoProto {
                        name: "cached_control".into(),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut partial = HashMap::from([(
            "cached_shape".into(),
            Tensor::new(7f32, &Device::Cpu).unwrap(),
        )]);
        assert!(candle_onnx::simple_eval(&model, partial.clone()).is_err());

        partial.insert(
            "cached_control".into(),
            Tensor::new(9f32, &Device::Cpu).unwrap(),
        );
        let outputs = candle_onnx::simple_eval(&model, partial).unwrap();
        assert_eq!(outputs["cached_shape"].to_scalar::<f32>().unwrap(), 7.0);
        assert_eq!(outputs["cached_control"].to_scalar::<f32>().unwrap(), 9.0);
    }

    #[test]
    fn shape_output_cache_reuses_only_matching_input_shapes() {
        use candle_onnx::onnx::{GraphProto, ModelProto, NodeProto, ValueInfoProto};

        let model = ModelProto {
            graph: Some(GraphProto {
                node: vec![NodeProto {
                    name: "shape".into(),
                    op_type: "Shape".into(),
                    input: vec!["model_input".into()],
                    output: vec!["shape_output".into()],
                    ..Default::default()
                }],
                output: vec![ValueInfoProto {
                    name: "shape_output".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut graph = CandleGraph {
            proto: model,
            initializers: HashMap::new(),
            shape_cache_names: vec!["shape_output".into()],
            shape_output_cache: Mutex::new(HashMap::new()),
            shape_cache_enabled: true,
        };
        let input = |shape| {
            HashMap::from([(
                "model_input".into(),
                Tensor::zeros(shape, candle_core::DType::F32, &Device::Cpu).unwrap(),
            )])
        };

        let first = graph.run(input((2, 3))).unwrap();
        assert_eq!(first["shape_output"].to_vec1::<i64>().unwrap(), vec![2, 3]);
        graph.proto.graph.as_mut().unwrap().node[0].op_type = "Unsupported".into();

        let repeated_shape = graph.run(input((2, 3))).unwrap();
        assert_eq!(
            repeated_shape["shape_output"].to_vec1::<i64>().unwrap(),
            vec![2, 3]
        );
        assert!(graph.run(input((3, 2))).is_err());
    }
}
