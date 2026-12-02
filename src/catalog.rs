//! Static catalog bits mirrored from the Python module (bucket layout).

use std::collections::HashMap;

pub fn piper_model_files() -> HashMap<String, String> {
    let mut m = HashMap::new();
    for v in [
        "ngochuyen",
        "kinhphat",
        "taian4",
        "thientam",
        "vunga",
        "calmwoman3688",
    ] {
        m.insert(v.to_string(), format!("{v}.onnx"));
    }
    m.insert(
        "vais1000medium".to_string(),
        "vi_VN-vais1000-medium.onnx".to_string(),
    );
    m
}
