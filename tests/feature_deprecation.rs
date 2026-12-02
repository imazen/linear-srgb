#![deny(deprecated)]

use linear_srgb::default::{linear_to_srgb_slice, srgb_to_linear_slice};
use linear_srgb::precise;

#[test]
fn active_conversions_are_available_with_legacy_features() {
    let mut samples = [0.0, 1.0];
    srgb_to_linear_slice(&mut samples);
    linear_to_srgb_slice(&mut samples);

    assert_eq!(samples, [0.0, 1.0]);
    assert_eq!(precise::srgb_to_linear(1.0), 1.0);
}
