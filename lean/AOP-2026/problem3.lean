import Init.Data.Function
open Function (Surjective)

def ExistsNonFix (A : Type) : Type :=
  {f : A → A // ∀ x : A, x ≠ f x}

-- Challenges

theorem lawvere {A B : Type} (h₁ : ExistsNonFix B) (f : A → A → B) : ¬ Surjective f := by
  obtain ⟨g, hnofix⟩ := h₁
  let f' := fun (a: A) => g (f a a)

  have h : ∀ a, ∃ (b: A), f a b ≠ f' a := by
    intro a
    subst f'
    simp
    exact ⟨a, hnofix (f a a)⟩

  false_or_by_contra
  rename_i hsur
  rewrite [Surjective] at hsur
  obtain ⟨fa, heq⟩ := hsur f'
  obtain ⟨b, hne⟩ := h fa
  grind

def eee : Empty → Empty → Empty := Empty.elim

def ee_no_fix : ExistsNonFix Empty := by
  have hno : ∀ (x : Empty), x ≠ x.elim := by
    intro x
    cases x
  exact ⟨Empty.elim, hno⟩

theorem cantor {A : Type} (f : A → A → Bool) : ¬ Surjective f :=
  lawvere ⟨not, (by simp)⟩ f
