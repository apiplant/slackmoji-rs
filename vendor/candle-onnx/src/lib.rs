use candle::Result;
use prost::Message;

pub mod onnx {
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}

pub mod eval;
pub use eval::{
    dtype, simple_eval, simple_eval_with_custom_ops, simple_eval_with_depthwise,
    simple_eval_with_fused_ops, simple_eval_with_fused_ops_and_gather, DepthwiseConv2d, Gather,
    RmsNorm, Silu,
};

pub fn read_file<P: AsRef<std::path::Path>>(p: P) -> Result<onnx::ModelProto> {
    let buf = std::fs::read(p)?;
    onnx::ModelProto::decode(buf.as_slice()).map_err(candle::Error::wrap)
}
