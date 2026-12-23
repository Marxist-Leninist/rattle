fn main() {
    println!("cargo:rustc-link-search=native=../../crates/openq_export");
    println!("cargo:rustc-link-lib=dylib=rattle_openq_core");
}
