import unittest

from workflows.hoffie.zm00001eb002590_identity.paper_protein_match import average_mass, elemental_formula


class TestElementalFormula(unittest.TestCase):
    def test_single_glycine_is_free_amino_acid(self) -> None:
        self.assertEqual(elemental_formula("G"), {"C": 2, "H": 5, "N": 1, "O": 2, "S": 0})

    def test_dipeptide_loses_one_water(self) -> None:
        # Gly-Ala: C2H5NO2 + C3H7NO2 - H2O = C5H10N2O3
        self.assertEqual(elemental_formula("GA"), {"C": 5, "H": 10, "N": 2, "O": 3, "S": 0})


class TestAverageMass(unittest.TestCase):
    def test_water(self) -> None:
        self.assertAlmostEqual(average_mass({"H": 2, "O": 1}), 18.01528, places=4)


if __name__ == "__main__":
    unittest.main()
