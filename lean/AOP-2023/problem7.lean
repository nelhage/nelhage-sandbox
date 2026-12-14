axiom T : Type
axiom f : T → T

-- marked noncomputable as f may be noncomputable
@[simp]
noncomputable def tortoise (p : T × T) : T × T := (f p.1, p.2)
@[simp]
noncomputable def hare (p : T × T) : T × T := (p.1, f p.2)

inductive Run : T × T → (length : Nat) → Prop where
| empty : Run (c , c) 0
| step  : Run (tortoise p) n → Run p (Nat.succ n)

-- Run (x, y) n ↔ Nat.repeat f n x = y

@[simp]
def Loop (n : Nat) : Prop := ∃ c : T, Run (c , c) n

noncomputable def race (p : T × T) : T × T := hare (hare (tortoise p))

theorem repeat_transpose {x : T} :
  Nat.repeat f n (f x) = f (Nat.repeat f n x) := by
  induction n with
  | zero   => simp [Nat.repeat]
  | succ m ih =>
    simp [Nat.repeat]
    congr

theorem repeat_succ {x : T} :
  (Nat.repeat f n.succ x) = f (Nat.repeat f n x) := by
  induction n with
  | zero   => simp [Nat.repeat]
  | succ m ih =>
    congr

theorem repeat_race :
  Nat.repeat race n (x, y) = (Nat.repeat f n x, Nat.repeat f n (Nat.repeat f n y)) := by
  induction n with
  | zero =>
    simp [Nat.repeat]
  | succ m ih =>
    simp [Nat.repeat, race]
    rewrite [ih]
    constructor
    . simp
    . simp
      rewrite [← repeat_succ]
      congr 1
      conv =>
        rhs
        rewrite [repeat_transpose, ← repeat_succ]

theorem repeat_is_run (n : Nat) c : Run (c, Nat.repeat f n c) n :=
  let rec go (m : Nat) (h: m ≤ n) : Run (Nat.repeat f (n - m) c, Nat.repeat f n c) m :=
    match m with
    | 0   => @Run.empty (Nat.repeat f n c)
    | k+1 => by have pred := go k (by omega)
                have h :
                  (Nat.repeat f (n - k) c, Nat.repeat f n c) =
                  tortoise (Nat.repeat f (n - (k + 1)) c, Nat.repeat f n c) := by
                  simp [tortoise]
                  rewrite [← repeat_succ]
                  grind
                rewrite [h] at pred
                exact pred.step

  by have x := go n (by omega)
     simp [Nat.repeat] at x
     exact x

theorem goal : Nat.repeat race n (x , x) = (c, c) → Loop n := by
  intro hr
  rewrite [repeat_race] at hr
  injection hr with l r
  have run := repeat_is_run n (Nat.repeat f n x)
  rewrite [r, l] at run
  exact ⟨c, run⟩
