-- import Mathlib.Algebra.BigOperators.Group.List.Basic

/--
Show that alternating sums of sublists over all sublists
only depend on L[0] for a list L
-/

-- Constructing all sublists
def subs {α : Type} : List α → List (List α)
  | [] => [[]]
  | x :: xs => subs xs ++ (subs xs).map (x :: ·)

-- Alternating sums over lists
def altSum : List Int → Int
  | [] => 0
  | x :: xs => x - altSum xs

-- Lemma from mathlib
-- theorem add_add_add_comm (a b c d : Int) : a + b + (c + d) = a + c + (b + d) := by
--   simp only [Int.add_left_comm, Int.add_assoc]

theorem sum_map_neg {α : Type} (f : α → Int) (l : List α) :
    (l.map (fun i => -f i)).sum = -(l.map f).sum := by
  induction l <;> simp_all
  rw [Int.add_comm]
  grind

theorem sum_map_add {T: Type} {l : List T} {f g: T → Int} :
  (List.map (fun (i : T) => f i + g i) l).sum = (List.map f l).sum + (List.map g l).sum := by
  induction l <;> simp_all
  grind

-- len(subsets) = 2^|xs|
theorem subs_length {α : Type} (xs : List α) :
    (subs xs).length = 2 ^ xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [subs]
    rw [List.length_append, List.length_map]
    rw [ih]
    rw [List.length_cons]
    rw [Nat.pow_succ, Nat.mul_two]


-- Challenges

-- The sum of alternating sums of x ∷ xs only depends on x
theorem altSum_subs (x : Int) (xs : List Int) :
    ((subs (x :: xs)).map altSum).sum = x * 2 ^ xs.length := by
  induction xs generalizing x with
  | nil =>
    simp [subs, altSum]
  | cons x' xs' ih =>
    rewrite [subs]
    rewrite [List.map_append, List.sum_append_int]
    rewrite [ih]
    simp

    have h : (altSum ∘ fun xs' => x :: xs') = fun xs' => x - altSum xs' := by
      funext
      simp [altSum]
    rewrite [h]
    simp only [Int.sub_eq_add_neg]
    simp [sum_map_add, List.map_const']
    simp [subs_length]
    rewrite [sum_map_neg, ih x']
    simp [Int.mul_comm]
    omega
