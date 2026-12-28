# Your second proof: putting two lists together

Putting two items in front of three gives five items. We can show this without knowing either list in advance. Split the first list into two cases: it is empty, or it has a first item and a shorter tail. This is the same idea as induction in [Your first proof](first-proof.md). The [example project](second-proof/) reuses that tutorial’s natural numbers and addition.

## 1. One list type for each element type

```antt
data List (A : Type 0) : Type 0 where
  nil : List A
  cons : A → List A → List A
```

An element type `A` gives you a type of lists, `List A`. The two constructors are `nil`, the empty list, and `cons`, which puts one element in front of a tail of the same element type. For example, `cons zero (cons (suc zero) nil)` holds zero followed by one.

## 2. Two functions, the same two cases

```antt
append : {A : Type 0} → List A → List A → List A
append nil ys = ys
append (cons x xs) ys = cons x (append xs ys)

length : {A : Type 0} → List A → Nat
length nil = zero
length (cons x xs) = suc (length xs)
```

Braces make `A` implicit: the checker infers it from the explicit list arguments. For example, `append (cons x nil) ys` becomes `cons x (append nil ys)`, then `cons x ys`. Neither step looks inside `ys`. That is why the proofs split on `xs`, not both lists.

## 3. Count the items after appending

```antt
length_append : {A : Type 0} (xs ys : List A) → length (append xs ys) ≡ plus (length xs) (length ys)
unfolding append length plus
length_append nil ys = refl
length_append (cons x xs) ys = ap suc (length_append xs ys)
```

When the first list is empty, both sides reduce to `length ys`. The `unfolding` line lets the checker take those steps; `refl` then proves the two sides are equal.

With `cons x xs`, both sides begin with `suc`. The recursive call proves equality of the expressions inside those calls to `suc`. The function `ap` applies the same function (here `suc`) to both sides of that equality. Recursion stops because it goes down to the shorter tail.

## 4. Change the grouping without changing the list

```antt
append_assoc : {A : Type 0} (xs ys zs : List A) → append (append xs ys) zs ≡ append xs (append ys zs)
unfolding append
append_assoc nil ys zs = refl
append_assoc (cons x xs) ys zs = ap (cons x) (append_assoc xs ys zs)
```

Here the equality is between lists, not lengths. You can change the parentheses, not reorder the elements. When the first list is empty, both groupings compute to `append ys zs`. Otherwise, both groupings start with `x` and the recursive call proves their tails equal. This time `ap` applies `cons x`, putting the same element at the front of each tail.

## Check the project

From `antt/docs/second-proof/`, run the following command using the same binary as in the first tutorial. The check admits both proofs. The elapsed time can vary.

```text
$ antt check --no-cache src
src/Lib.antt: 7 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `second`: 1 module(s), 7 declaration(s) admitted, 0 not, with 1 module(s) of its dependencies (1 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 7 declaration(s) admitted, 0 not, in 0.39 s
```

As an exercise, consider `append xs nil ≡ xs`. Why isn’t `refl` enough when `xs` is unknown? Look at the argument the clauses of `append` actually inspect.
