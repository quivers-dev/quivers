//! Index the entries a side module can share by symbol. Calling Table.get
//! on every private C++ function creates a JS wrapper and keeps it alive
//! for the interpreter's lifetime, even if only WASM ever calls it.
use std::{collections::HashSet, error::Error, fs, path::Path};
use wasm_encoder::{CustomSection, Section};
use wasmparser::{ElementItems, ElementKind, ExternalKind, Operator, Parser, Payload, TypeRef};

fn index(bytes: &[u8]) -> Result<Option<Vec<u32>>, Box<dyn Error>> {
    let mut imported = 0;
    let mut globals = 0;
    let mut base = None;
    let mut exported = HashSet::new();
    for section in Parser::new(0).parse_all(bytes) {
        match section? {
            Payload::ImportSection(imports) => {
                for import in imports.into_imports() {
                    let entry = import?;
                    match entry.ty {
                        TypeRef::Func(_) | TypeRef::FuncExact(_) => imported += 1,
                        TypeRef::Global(_) => {
                            if entry.module == "env" && entry.name == "__table_base" {
                                base = Some(globals);
                            }
                            globals += 1;
                        }
                        _ => {}
                    }
                }
            }
            Payload::ExportSection(exports) => {
                for export in exports {
                    let entry = export?;
                    if entry.kind == ExternalKind::Func {
                        exported.insert(entry.index);
                    }
                }
            }
            Payload::ElementSection(elements) if elements.count() == 1 => {
                let segment = elements.into_iter().next().unwrap()?;
                let ElementKind::Active {
                    table_index,
                    offset_expr,
                } = segment.kind
                else {
                    return Ok(None);
                };
                let mut offset = offset_expr.get_operators_reader();
                if table_index.unwrap_or(0) != 0
                    || !matches!(offset.read()?, Operator::GlobalGet { global_index } if Some(global_index) == base)
                    || !matches!(offset.read()?, Operator::End)
                    || !offset.eof()
                {
                    return Ok(None);
                }
                let ElementItems::Functions(entries) = segment.items else {
                    return Ok(None);
                };
                let mut slots = vec![entries.count()];
                for (slot, entry) in entries.into_iter().enumerate() {
                    let function = entry?;
                    if function < imported || exported.contains(&function) {
                        slots.push(u32::try_from(slot)?);
                    }
                }
                return Ok(Some(slots));
            }
            Payload::CodeSectionStart { .. } => break,
            _ => {}
        }
    }
    Ok(None)
}

pub fn annotate(path: &Path) -> Result<(), Box<dyn Error>> {
    let mut image = fs::read(path)?;
    if let Some(slots) = index(&image)? {
        println!("Eager table entries: {} of {}", slots.len() - 1, slots[0]);
        let data: Vec<u8> = slots.into_iter().flat_map(u32::to_le_bytes).collect();
        CustomSection {
            name: "quivers.table.v1".into(),
            data: data.into(),
        }
        .append_to(&mut image);
        fs::write(path, image)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::index;

    #[test]
    fn addressable_slots_include_imports_and_export_aliases() {
        let image = wat::parse_str(
            r#"(module
              (import "env" "f" (func $f))
              (import "env" "__memory_base" (global i32))
              (import "env" "__table_base" (global $base i32))
              (import "env" "__indirect_function_table" (table 4 funcref))
              (func $private)
              (func $public (export "g"))
              (elem (global.get $base) $f $private $public $public))"#,
        )
        .unwrap();
        assert_eq!(index(&image).unwrap(), Some(vec![4, 0, 2, 3]));
    }

    #[test]
    fn unrelated_offsets_keep_the_generic_linker() {
        let image =
            wat::parse_str("(module (table 1 funcref) (func $f) (elem (i32.const 0) $f))").unwrap();
        assert_eq!(index(&image).unwrap(), None);
    }
}
