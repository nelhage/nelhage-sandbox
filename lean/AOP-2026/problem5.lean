inductive Comp (α : Type) where
  | halt : α → Comp α
  | loop : Comp α

-- A computation `c` is "defined and equal to" `x` when it halts with the value `x`
abbrev DefEq {α : Type} (c : Comp α) (x : α) : Prop := c = Comp.halt x

-- A computation is "defined" when it is defined and equal to some `x`
abbrev Defined (m : Comp Nat) : Prop := ∃ x : Nat, DefEq m x

-- A computation is "undefined" when it is not defined and equal to any `x`
abbrev Undefined (m : Comp Nat) : Prop := ∀ x : Nat, ¬ DefEq m x

-- We assume an evaluation function
axiom eval : Nat → Nat → Comp Nat

inductive Dom : Nat → Nat → Prop where
  | accept {x e : Nat} : Defined (eval e x) → Dom e x

abbrev Enumerates (e : Nat) (A : Nat → Prop) : Prop :=
  ∀ n : Nat, Dom e n ↔ A n

abbrev Halts (e : Nat) : Prop := Defined (eval e e)

abbrev Loops (e : Nat) : Prop := Undefined (eval e e)


-- ********* CHALLENGE BEGINS *********

-- 1. Show that a function cannot both halt and loop
theorem halt_and_loop_false (e : Nat) : Halts e → Loops e → False := by
  intro hh hl
  obtain ⟨x, hde⟩ := hh
  have := hl x
  contradiction

-- 2. Show that all functions either halt or loop
theorem halt_or_loop (e : Nat) : Halts e ∨ Loops e := by
  let ev := eval e e

  cases he : ev with
  | halt a =>
    left
    exact ⟨a, he⟩
  | loop =>
    right
    intro x
    subst ev
    rewrite [he]
    intro
    contradiction

-- 3. Show that there is no `e` that enumerates `Loops`
theorem turing (e : Nat) : ¬ Enumerates e Loops := by
  intro he
  unfold Enumerates at he
  obtain iff := (he e)
  obtain fwd := iff.1
  obtain bwd := iff.2
  let eve := (eval e e)
  -- by_cases hh : (Halts e)
  -- . have ⟨a, heq⟩ := hh
  --   have hl : Loops e := fwd ⟨a, heq⟩
  --   exact halt_and_loop_false e hh hl
  -- .
  cases hev : eve with
  | halt a =>
    have hh : Halts e := ⟨a, hev⟩
    have hl : Loops e := fwd ⟨a, hev⟩
    exact halt_and_loop_false e hh hl
  | loop =>
    have hl : Loops e := by
      intro x
      subst eve
      rewrite [hev]
      intro
      contradiction
    have hd : Dom e e := bwd hl
    have ⟨x, hdef⟩ := hd
    have hh : Halts e := ⟨x, hdef⟩
    exact halt_and_loop_false e hh hl

-- ********* CHALLENGE ENDS ********* --


-- Extra material: finishing the connection to the undecidability of halting

-- Defining complement explicitly (with prime to distinguish from the Prelude)

abbrev Complement' (P : Nat → Prop) : Nat → Prop := fun n => ¬ P n

-- Showing that `Loops` is the complement of `Halts`
theorem not_halt_loop {e : Nat} : Complement' Halts e → Loops e :=
  fun h x hx => h ⟨x, hx⟩

theorem loop_not_halt {e : Nat} : Loops e → Complement' Halts e :=
  fun hl h => halt_and_loop_false e h hl

theorem loop_iff_not_halt {e : Nat} : Complement' Halts e ↔ Loops e :=
  ⟨not_halt_loop, loop_not_halt⟩

-- A theorem in computability theory says that a predicate and its complement are c.e.
-- exactly when the predicate is decidable. Since our coding here is opaque, we can take
-- the statement as a definition of "decidable":
def Decidable' (P : Nat → Prop) : Prop :=
  (∃ e, Enumerates e P) ∧ (∃ e, Enumerates e (Complement' P))

-- Concluding that the halting problem is not decidable, using that `Loops` is not c.e.
theorem turing_full : ¬ Decidable' Halts := by
  intro ⟨_, e, Hen⟩
  exact turing e (fun n => (Hen n).trans loop_iff_not_halt)
