//! Let CPython's trashcan account for browser call frames as well as the
//! Emscripten data stack. Only used on the exact pyjs image pinned in build.py.
//!
//! CPython 3.14's _Py_Dealloc computes its margin by shifting the distance
//! from the stack limit right by 13. On wasm a destructor need not allocate
//! *any* linear stack space. At depth 64 report zero remaining margins;
//! CPython already queues GC objects and drains them as callers unwind.
//! This only tightens the guard. The normal VM stack bounds remain intact.

mod worker_table;

use std::{env, error::Error, fs};
use wasm_encoder::{
    CodeSection, ConstExpr, Function, GlobalSection, GlobalType, Instruction as I, Module,
    RawSection, ValType,
    reencode::{Reencode, RoundtripReencoder},
};
use wasmparser::{ExternalKind, FunctionBody, Parser, Payload, TypeRef};

fn adjust(f: &mut Function, depth: u32, delta: i32) {
    f.instruction(&I::GlobalGet(depth));
    f.instruction(&I::I32Const(delta));
    f.instruction(&I::I32Add);
    f.instruction(&I::GlobalSet(depth));
}

fn guard(body: FunctionBody<'_>, depth: u32) -> Result<Function, Box<dyn Error>> {
    let mut encode = RoundtripReencoder;
    let mut f = encode.new_function_with_parsed_locals(&body)?;
    let mut reader = body.get_operators_reader()?;
    let (mut margins, mut exits) = (0, 0);
    let mut shift = false;
    adjust(&mut f, depth, 1);
    while !reader.eof() {
        let op = encode.parse_instruction(&mut reader)?;
        if matches!(op, I::Return) || (reader.eof() && matches!(op, I::End)) {
            adjust(&mut f, depth, -1);
            exits += 1;
        }
        f.instruction(&op);
        if shift && matches!(op, I::I32ShrS) {
            // select(original_margin, 0, depth < 64)
            f.instruction(&I::I32Const(0));
            f.instruction(&I::GlobalGet(depth));
            f.instruction(&I::I32Const(64));
            f.instruction(&I::I32LtU);
            f.instruction(&I::Select);
            margins += 1;
        }
        shift = matches!(op, I::I32Const(13));
    }
    if (margins, exits) != (1, 2) {
        return Err("review CPython deallocator margin and returns".into());
    }
    Ok(f)
}

fn instrument(image: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut module = Module::new();
    let mut code = CodeSection::new();
    let (mut index, mut imported_globals) = (0, 0);
    let (mut target, mut depth) = (None, None);
    let mut changed = false;
    for payload in Parser::new(0).parse_all(image) {
        let section = payload?;
        let raw = section.as_section();
        match section {
            Payload::ImportSection(imports) => {
                for entry in imports.into_imports() {
                    match entry?.ty {
                        TypeRef::Func(_) | TypeRef::FuncExact(_) => index += 1,
                        TypeRef::Global(_) => imported_globals += 1,
                        _ => {}
                    }
                }
            }
            Payload::GlobalSection(globals) => {
                let mut out = GlobalSection::new();
                depth = Some(imported_globals + globals.count());
                RoundtripReencoder.parse_global_section(&mut out, globals)?;
                out.global(
                    GlobalType {
                        val_type: ValType::I32,
                        mutable: true,
                        shared: false,
                    },
                    &ConstExpr::i32_const(0),
                );
                module.section(&out);
                continue;
            }
            Payload::ExportSection(exports) => {
                for export in exports {
                    let e = export?;
                    if e.name == "_Py_Dealloc" && e.kind == ExternalKind::Func {
                        target = Some(e.index);
                    }
                }
            }
            Payload::CodeSectionStart { .. } => continue,
            Payload::CodeSectionEntry(body) => {
                if Some(index) == target {
                    code.function(&guard(body, depth.ok_or("missing globals")?)?);
                    changed = true;
                } else {
                    code.raw(body.as_bytes());
                }
                index += 1;
                continue;
            }
            _ => {}
        }
        if !code.is_empty() {
            module.section(&code);
            code = CodeSection::new();
        }
        if let Some((id, range)) = raw {
            let span = usize::try_from(range.start)?..usize::try_from(range.end)?;
            let data = image.get(span).ok_or("section lies outside pyjs image")?;
            module.section(&RawSection { id, data });
        }
    }
    if !changed {
        return Err("missing CPython deallocator".into());
    }
    Ok(module.finish())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let path = args.next().ok_or("expected pyjs worker image")?;
    if path == "--table" {
        return worker_table::annotate(std::path::Path::new(
            &args.next().ok_or("expected side module")?,
        ));
    }
    let output = instrument(&fs::read(&path)?)?;
    fs::write(path, output)?;
    Ok(())
}
