# Space catalogue

An object declaration names a sized space by its constructor, as in `object Weight : Real 4` or
`object Frames : Stiefel 5 2`. `SPACES` holds one row per constructor: the size arguments it
takes, the options it accepts, whether its sizes fuse into one width, the runtime space class it
builds, and, for a coordinate space, the type of its coordinates. The parser, the compiler, the
program checker and the transpiler read the constructors from this one table.

::: quivers.dsl.spaces
