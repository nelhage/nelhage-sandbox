inductive Symbol : Type where
| O : Symbol
| C : Symbol

inductive M : List Symbol → Prop where
| empty : M []
| juxt  : M a → M b → M (a ++ b)
| nest  : M a → M (Symbol.O :: a ++ [ Symbol.C ])

inductive ListOf (P : List Symbol → Prop) : List Symbol → Prop where
| empty : ListOf P []
| cons  : P a → ListOf P b → ListOf P (a ++ b)

inductive N : List Symbol → Prop where
| nest : ListOf N a → N (Symbol.O :: a ++ [ Symbol.C ])

abbrev L := ListOf N

theorem ListOf.append (x : L a) (y : L b) : L (a ++ b) :=
  match x with
  | empty => y
  | @cons _ a' b' l r  =>
    let h := List.append_assoc a' b' b
    h ▸ ListOf.cons l (r.append y)

theorem goal: M s → L s := by
  intro m
  induction m with
  | empty =>
    exact .empty
  | @juxt l r hml hmr hll hlr =>
    exact (hll.append hlr)
  | nest hm ih =>
    have x := (ListOf.cons (N.nest ih) (ListOf.empty))
    rewrite [List.append_nil] at x
    exact x

theorem goal': (m : M s) → L s
  | .empty => ListOf.empty
  | M.juxt hml hmr =>
    (goal' hml).append (goal' hmr)
  | .nest hm =>
    let x := (ListOf.cons (N.nest (goal' hm)) ListOf.empty)
    by rewrite [List.append_nil] at x
       exact x

-- Lean's support for mutual induction is terrible!
-- Serious bonus points for anyone who can prove this one:
theorem goalBwd : L s → M s
  | .empty => M.empty
  | ListOf.cons l r =>
    match l with
    | .nest a =>
       M.juxt (M.nest (goalBwd a)) (goalBwd r)
  termination_by s.length
