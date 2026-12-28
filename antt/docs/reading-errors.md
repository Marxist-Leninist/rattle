# Reading an AnTT error

The first line usually tells you where to look: `src/Lib.antt:line:column`, then the kind of error and a message. Start there. A later error may be a consequence of the first one.

Try each example separately. In a fresh directory, create `antt-project.json` containing `{"name":"demo"}`, then put the whole example in `src/Lib.antt`. From that directory run:

```sh
antt check --no-cache src/Lib.antt
```

The output under each example is its diagnostic, not the command's timing or summary. Make the change and run the same command again. None of the examples needs the standard library.

## `Parse`: a type is missing its level

```
data Bit : Type where
  bit : Bit
```

```text
src/Lib.antt:1:17: Parse: expected a universe level: a numeral, a level name, `_`, or `(ℓ ⊔ ℓ')`, `(ℓ + 1)`, found `where`
```

The reader has not reached the constructor. It is still looking for the level after `Type`. Write `Type 0` for this ordinary data type.

## `Scope`: a name is not in scope

```
data Bool : Type 0 where
  true false : Bool

flip : Bool → Bool
flip true = flase
flip false = true
```

```text
src/Lib.antt:5:13: Scope: `flase` is not in scope; did you mean `false`? (in `flip`)
```

The spelling in the right-hand side does not name a constructor, an argument or a definition visible here. Replace `flase` with `false`. If a correctly spelled name lives in another module, check the module's export and your import.

## `TypeMismatch`: a term has the wrong type

```
data Bool : Type 0 where
  true false : Bool

data Nat : Type 0 where
  zero : Nat
  suc : Nat → Nat

keep : Bool → Nat → Bool
keep flag count = count
```

```text
src/Lib.antt:9:19: TypeMismatch: expected type `Bool`, but this has type `Nat` (in `keep`)
```

Read the expected and actual types separately. The result promises a Bool; count came from the Nat argument. Return `flag`, the Boolean argument. Changing the signature would change the function you promised to its callers.

## `goal ?`: a hole is not a finished program

```
data Bool : Type 0 where
  true false : Bool

flip : Bool → Bool
flip true = ?
flip false = true
```

```text
src/Lib.antt:5:13: goal ? in `flip`
  ⊢ Bool
```

The question mark is an unfinished expression. The goal display tells you which type belongs there, not which Boolean value you meant. Here the function negates its input, so replace `?` with `false`. Check again without allowing holes.

## `ExpectedFunctionType`: a value is being called as a function

```
data Bool : Type 0 where
  true false : Bool

keep : Bool → Bool
keep flag = flag flag
```

```text
src/Lib.antt:5:13: ExpectedFunctionType: this is applied to an argument but has type `Bool`, which is not a function or extension (path) type (in `keep`)
```

Putting two terms side by side is a call. Its left-hand term must have a function type, but flag is a Boolean value. If you meant to return the argument, write `keep flag = flag`; no call is needed.

## `MissingCases`: a match forgets one constructor

```
data Bool : Type 0 where
  true false : Bool

flip : Bool → Bool
flip true = false
```

```text
src/Lib.antt:5:6: MissingCases: no clause covers the case `flip false`, and its index equations do not rule it out; write the clause `flip false = …` (in `flip`)
```

There is a result for true but nothing tells the checker what flip does with false. Add a clause for the missing constructor: `flip false = true`.

## `OverlappingClauses`: two clauses claim the same input

```
data Bool : Type 0 where
  true false : Bool

flip : Bool → Bool
flip true = false
flip true = true
flip false = true
```

```text
src/Lib.antt:6:1: OverlappingClauses: clauses 1, 2 all match `flip true`: the first takes it, so the others can never apply; take out all but one, or put the narrower patterns first (in `flip`)
```

Two clauses prescribe answers for the same constructor. Their order does not make the second one a fallback. Remove the duplicate `flip true = true`, leaving one result for each constructor.

## `NotStructural`: a recursive call makes no progress

```
data Nat : Type 0 where
  zero : Nat
  suc : Nat → Nat

down : Nat → Nat
down zero = zero
down (suc n) = down (suc n)
```

```text
src/Lib.antt:7:16: NotStructural: in `down`: write the pattern's own variable at the argument that gets smaller; if only a size gets smaller, match on an index or an added number that counts it, and pass the smaller number at the call
  the call `down (suc n)` is not structural: at no argument is what it passes a proper part of that argument's own pattern (antt reads the text of the call against the patterns; a blank argument counts as what unification forces, any other blank as the pattern again)
```

The recursive call rebuilds its input exactly. Giving the definition a base clause does not make that call reach it. Call `down n` instead: n is the smaller piece exposed by matching suc.

## `ConstructorArity`: a constructor pattern is missing an argument

```
data Nat : Type 0 where
  zero : Nat
  suc : Nat → Nat

pred : Nat → Nat
pred zero = zero
pred suc = zero
```

```text
src/Lib.antt:7:6: ConstructorArity: `suc` has one explicit field, and this pattern writes 0; write one pattern after `suc`; `suc` is a constructor, so a variable wants another name (in `pred`)
src/Lib.antt:7:6: note: `suc` here is a constructor of `Nat`, so this pattern matches it and binds no variable. To bind a variable, use another name (in `pred`)
```

The pattern must describe a whole Nat. The constructor suc has one field; writing its name alone leaves out the smaller Nat. Bind the field in `pred (suc n) = n`. The parentheses make the constructor and its field a single pattern.

## `NotYetSupported`: two independent functions were grouped as mutually recursive

```
data Nat : Type 0 where
  zero : Nat
  suc : Nat → Nat

data Bool : Type 0 where
  true false : Bool

mutual
  down : Nat → Nat
  down zero = zero
  down (suc k) = down k

  pick : Bool → Nat
  pick true = zero
  pick false = zero
```

```text
src/Lib.antt:9:3: note: refused with its `mutual` block: see `pick` (in `down`)
src/Lib.antt:13:3: NotYetSupported: in `pick`: declare `pick` before the block: the block's functions do not all call each other; or let every function of the block recurse on one type, or on types of one `mutual` block
  the functions `down`, `pick` cannot be compiled together: the arguments on which they recurse are not of one type, nor of types declared in one `mutual` block
```

This mutual block groups a function matching a Nat with another matching a Bool. The diagnostic describes a combination the checker does not implement, not a misspelled type. Neither definition calls the other. Remove `mutual` and write them as separate top-level definitions; keep down's ordinary self-recursion.

For longer examples with the surrounding reasoning, see [Your first proof](first-proof.md) and [Reading a goal](primer-goals.md).
