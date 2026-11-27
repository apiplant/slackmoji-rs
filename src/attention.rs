use std::collections::{HashMap, HashSet};

use candle_onnx::onnx::{GraphProto, NodeProto, tensor_proto::DataType};

/// Candle's half-precision CUDA softmax performs the reductions in FP32.
/// Keep scores and probabilities in FP16 across the two surrounding GEMMs.
pub(crate) fn fuse_softmax_casts(graph: &mut GraphProto) {
    let producers: HashMap<_, _> = graph
        .node
        .iter()
        .enumerate()
        .flat_map(|(index, node)| node.output.iter().map(move |value| (value.as_str(), index)))
        .collect();
    let mut uses = HashMap::new();
    for name in graph
        .node
        .iter()
        .flat_map(|node| &node.input)
        .chain(graph.output.iter().map(|output| &output.name))
    {
        *uses.entry(name.as_str()).or_insert(0usize) += 1;
    }
    let cast_to = |node: &NodeProto, target: DataType| {
        node.op_type == "Cast"
            && node.input.len() == 1
            && node.output.len() == 1
            && node
                .attribute
                .iter()
                .any(|attr| attr.name == "to" && attr.i == target as i64)
    };
    let mut removed = HashSet::new();
    let mut replacements = HashMap::new();
    for (index, post_cast) in graph.node.iter().enumerate() {
        if !cast_to(post_cast, DataType::Float16) {
            continue;
        }
        let probs = post_cast.input[0].as_str();
        let Some(&softmax_index) = producers.get(probs) else {
            continue;
        };
        let softmax = &graph.node[softmax_index];
        if uses.get(probs) != Some(&1)
            || softmax.op_type != "Softmax"
            || softmax.input.len() != 1
            || softmax.output.len() != 1
            || !softmax
                .attribute
                .iter()
                .any(|attr| attr.name == "axis" && attr.i == -1)
        {
            continue;
        }
        let scores = softmax.input[0].as_str();
        let Some(&pre_cast_index) = producers.get(scores) else {
            continue;
        };
        let pre_cast = &graph.node[pre_cast_index];
        if uses.get(scores) != Some(&1)
            || !cast_to(pre_cast, DataType::Float)
            || !pre_cast.input[0].ends_with("__candle_product_f16")
        {
            continue;
        }
        removed.extend([pre_cast_index, softmax_index]);
        let mut replacement = softmax.clone();
        replacement.input.clone_from(&pre_cast.input);
        replacement.output.clone_from(&post_cast.output);
        replacements.insert(index, replacement);
    }
    graph.node = std::mem::take(&mut graph.node)
        .into_iter()
        .enumerate()
        .filter_map(|(index, node)| {
            (!removed.contains(&index)).then(|| replacements.remove(&index).unwrap_or(node))
        })
        .collect();
}
