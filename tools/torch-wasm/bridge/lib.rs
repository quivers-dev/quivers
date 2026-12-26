use pyo3::prelude::*;
mod check;
mod compose;
mod convert;
mod error;
mod expr;
mod gat;
mod grammar_boundary;
mod hom;
mod inst;
mod lens;
mod lexicon;
mod parse;
mod protocols;
mod protolens_fleet;
mod schema;
mod term;
mod theory_identity;
mod vcs;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    error::register(m)?;
    schema::register(m)?;
    parse::register(m)?;
    protocols::register(m)?;
    check::register(m)?;
    lexicon::register(m)?;
    vcs::register(m)?;
    expr::register(m)?;
    theory_identity::register(m)?;
    inst::register(m)?;
    gat::register(m)?;
    m.add_class::<hom::PyTheoryMorphism>()?;
    lens::register(m)?;
    protolens_fleet::register(m)?;
    compose::register(m)
}
