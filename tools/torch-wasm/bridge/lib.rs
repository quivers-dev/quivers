use pyo3::prelude::*;
mod compose;
mod convert;
mod error;
mod gat;
mod grammar_boundary;
mod hom;
mod parse;
mod schema;
mod term;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    error::register(m)?;
    schema::register(m)?;
    parse::register(m)?;
    gat::register(m)?;
    m.add_class::<hom::PyTheoryMorphism>()?;
    compose::register(m)
}
