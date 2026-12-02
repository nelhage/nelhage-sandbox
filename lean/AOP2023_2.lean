variable {T : Type}
def Relation (T : Type) := (T → T → Prop)

def Commutes (R1 R2 : Relation T) : Prop :=
  ∀{x y z}, R1 x y → R2 x z → ∃ t, R2 y t ∧ R1 z t

def Diamond (R : Relation T) : Prop := Commutes R R

inductive Star (R : Relation T) : Relation T where
| rule  : ∀ {x y}, R x y → Star R x y
| refl  : ∀ {x}, Star R x x
| trans : ∀ {x y z}, Star R x y → Star R y z → Star R x z

theorem strip : ∀{R : Relation T}, Diamond R → Commutes (Star R) R := by
  intros R hD
  intros x y z hStar Rxz

  induction hStar generalizing z with
  | rule Rxy => obtain ⟨t, Ryt, Rzt⟩ := hD Rxy Rxz
                exact ⟨t, Ryt, .rule Rzt⟩
  | refl => exact ⟨z, Rxz, .refl⟩
  | @trans x' y' z' Sxy Syz =>
      rename_i ihx ihy
      obtain ⟨t, Ryt, SRzt⟩ := ihx Rxz
      obtain ⟨t₂, Rzt, SRyt⟩ := ihy Ryt
      have SRzt := Star.trans SRzt SRyt
      exact ⟨t₂, Rzt, SRzt⟩
