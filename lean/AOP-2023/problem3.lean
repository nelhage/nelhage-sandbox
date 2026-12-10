inductive subseq {A : Type} : List A → List A → Prop where
| subseq_nil : subseq [] []
| subseq_cons : ∀{xs ys}{x}, subseq xs ys → subseq (x :: xs) (x :: ys)
| subseq_skip : ∀{x}{xs ys}, subseq xs ys → subseq xs (x :: ys)
infix:50 " ⊑ " => subseq

theorem subseq_refl : ∀{A : Type} (xs : List A), xs ⊑ xs := by
  intro A xs
  induction xs with
  | nil => exact .subseq_nil
  | cons _ _ ih => exact .subseq_cons ih

theorem nil_subseq : ∀{A : Type}{xs : List A}, .nil ⊑ xs := by
  intro A xs
  induction xs with
  | nil => exact .subseq_nil
  | cons _ _ ih => exact .subseq_skip ih

theorem subseq_trans : ∀{A : Type}{xs ys zs : List A}, xs ⊑ ys → ys ⊑ zs → xs ⊑ zs := by
  intro A xs ys zs hxy hyz
  induction hyz generalizing xs with
  | subseq_nil  => exact hxy
  | subseq_cons _ ih =>
    cases hxy with
    | subseq_cons hc =>
      exact .subseq_cons (ih hc)
    | subseq_skip hs =>
      exact .subseq_skip (ih hs)
  | subseq_skip hs ih =>
    exact .subseq_skip (ih hxy)

theorem subseq_len : ∀{A : Type}{xs ys : List A}, xs ⊑ ys → List.length xs ≤ List.length ys := by
  intro A xs ys hxy
  induction hxy <;> grind

theorem subseq_antisym : ∀{A : Type}{xs ys : List A}, xs ⊑ ys → ys ⊑ xs → xs = ys := by
  intro A xs ys hxy hyx
  induction hxy with
  | subseq_nil => rfl
  | subseq_cons _ ih =>
    cases hyx with
    | subseq_cons hc =>
      congr
      exact ih hc
    | subseq_skip hs =>
      grind [→ subseq_len]
  | subseq_skip hs ih =>
    grind [→ subseq_len]
