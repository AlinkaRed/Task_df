from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, lit, when
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
import unittest


def get_products_with_categories(products_df: DataFrame,
                                 categories_df: DataFrame,
                                 product_category_links_df: DataFrame) -> DataFrame:
    """
    Возвращает датафрейм с парами 'Имя продукта - Имя категории'
    и продуктами без категорий.

    Args:
        products_df: Датафрейм продуктов с колонками ['product_id', 'product_name']
        categories_df: Датафрейм категорий с колонками ['category_id', 'category_name']
        product_category_links_df: Датафрейм связей с колонками ['product_id', 'category_id']

    Returns:
        Датафрейм с колонками ['product_name', 'category_name']
    """

    required_product_cols = ['product_id', 'product_name']
    required_category_cols = ['category_id', 'category_name']
    required_link_cols = ['product_id', 'category_id']

    for col_name in required_product_cols:
        if col_name not in products_df.columns:
            raise ValueError(f"Отсутствует колонка {col_name} в products_df")

    for col_name in required_category_cols:
        if col_name not in categories_df.columns:
            raise ValueError(f"Отсутствует колонка {col_name} в categories_df")

    for col_name in required_link_cols:
        if col_name not in product_category_links_df.columns:
            raise ValueError(f"Отсутствует колонка {col_name} в product_category_links_df")

    product_category_pairs = (
        product_category_links_df
        .join(products_df, "product_id")
        .join(categories_df, "category_id")
        .select("product_name", "category_name")
    )

    products_with_links = (
        product_category_links_df
        .select("product_id")
        .distinct()
    )

    products_without_categories = (
        products_df
        .join(products_with_links, "product_id", "left_anti")
        .select(
            col("product_name"),
            lit(None).cast(StringType()).alias("category_name")
        )
    )

    result_df = product_category_pairs.union(products_without_categories)

    return result_df.orderBy("product_name", "category_name")


class TestProductsWithCategories(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Создаем Spark сессию для тестов"""
        cls.spark = SparkSession.builder \
            .appName("ProductsCategoriesTest") \
            .master("local[2]") \
            .getOrCreate()

    @classmethod
    def tearDownClass(cls):
        """Останавливаем Spark сессию после тестов"""
        cls.spark.stop()

    def setUp(self):
        """Создаем тестовые данные перед каждым тестом"""

        # Схема для продуктов
        self.products_schema = StructType([
            StructField("product_id", IntegerType(), True),
            StructField("product_name", StringType(), True)
        ])

        # Схема для категорий
        self.categories_schema = StructType([
            StructField("category_id", IntegerType(), True),
            StructField("category_name", StringType(), True)
        ])

        # Схема для связей
        self.links_schema = StructType([
            StructField("product_id", IntegerType(), True),
            StructField("category_id", IntegerType(), True)
        ])

    def test_basic_functionality(self):
        """Тест базовой функциональности"""

        # Тестовые данные
        products_data = [
            (1, "Laptop"),
            (2, "Smartphone"),
            (3, "Book"),
            (4, "Tablet")
        ]

        categories_data = [
            (1, "Electronics"),
            (2, "Computers"),
            (3, "Mobile")
        ]

        links_data = [
            (1, 1),
            (1, 2),
            (2, 1),
            (2, 3),
            (4, 1)
        ]

        products_df = self.spark.createDataFrame(products_data, self.products_schema)
        categories_df = self.spark.createDataFrame(categories_data, self.categories_schema)
        links_df = self.spark.createDataFrame(links_data, self.links_schema)

        result_df = get_products_with_categories(products_df, categories_df, links_df)
        result_data = sorted(result_df.collect(), key=lambda x: (x['product_name'] or '', x['category_name'] or ''))

        expected_data = [
            ("Book", None),
            ("Laptop", "Computers"),
            ("Laptop", "Electronics"),
            ("Smartphone", "Electronics"),
            ("Smartphone", "Mobile"),
            ("Tablet", "Electronics")
        ]

        self.assertEqual(len(result_data), len(expected_data))

        for i, (expected_product, expected_category) in enumerate(expected_data):
            self.assertEqual(result_data[i]['product_name'], expected_product)
            self.assertEqual(result_data[i]['category_name'], expected_category)

    def test_all_products_without_categories(self):
        """Тест когда у всех продуктов нет категорий"""

        products_data = [(1, "Product1"), (2, "Product2")]
        categories_data = [(1, "Category1")]
        links_data = []  # Нет связей

        products_df = self.spark.createDataFrame(products_data, self.products_schema)
        categories_df = self.spark.createDataFrame(categories_data, self.categories_schema)
        links_df = self.spark.createDataFrame(links_data, self.links_schema)

        result_df = get_products_with_categories(products_df, categories_df, links_df)
        result_data = sorted(result_df.collect(), key=lambda x: x['product_name'])

        expected_data = [("Product1", None), ("Product2", None)]

        self.assertEqual(len(result_data), len(expected_data))
        for i, (expected_product, expected_category) in enumerate(expected_data):
            self.assertEqual(result_data[i]['product_name'], expected_product)
            self.assertEqual(result_data[i]['category_name'], expected_category)

    def test_all_categories_without_products(self):
        """Тест когда у всех категорий нет продуктов"""

        products_data = [(1, "Product1")]
        categories_data = [(1, "Category1"), (2, "Category2")]
        links_data = []  # Нет связей

        products_df = self.spark.createDataFrame(products_data, self.products_schema)
        categories_df = self.spark.createDataFrame(categories_data, self.categories_schema)
        links_df = self.spark.createDataFrame(links_data, self.links_schema)

        result_df = get_products_with_categories(products_df, categories_df, links_df)
        result_data = result_df.collect()

        self.assertEqual(len(result_data), 1)
        self.assertEqual(result_data[0]['product_name'], "Product1")
        self.assertIsNone(result_data[0]['category_name'])

    def test_empty_datasets(self):
        """Тест с пустыми датасетами"""

        empty_products_df = self.spark.createDataFrame([], self.products_schema)
        empty_categories_df = self.spark.createDataFrame([], self.categories_schema)
        empty_links_df = self.spark.createDataFrame([], self.links_schema)

        result_df = get_products_with_categories(empty_products_df, empty_categories_df, empty_links_df)
        result_data = result_df.collect()

        self.assertEqual(len(result_data), 0)

    def test_missing_columns(self):
        """Тест проверки отсутствующих колонок"""

        invalid_products_schema = StructType([
            StructField("product_id", IntegerType(), True)
        ])

        products_df = self.spark.createDataFrame([(1,)], invalid_products_schema)
        categories_df = self.spark.createDataFrame([], self.categories_schema)
        links_df = self.spark.createDataFrame([], self.links_schema)

        with self.assertRaises(ValueError) as context:
            get_products_with_categories(products_df, categories_df, links_df)

        self.assertIn("Отсутствует колонка product_name", str(context.exception))

    def test_duplicate_relationships(self):
        """Тест с дублирующимися связями"""

        products_data = [(1, "Product1")]
        categories_data = [(1, "Category1")]
        links_data = [(1, 1), (1, 1)]

        products_df = self.spark.createDataFrame(products_data, self.products_schema)
        categories_df = self.spark.createDataFrame(categories_data, self.categories_schema)
        links_df = self.spark.createDataFrame(links_data, self.links_schema)

        result_df = get_products_with_categories(products_df, categories_df, links_df)
        result_data = result_df.collect()

        self.assertEqual(len(result_data), 1)
        self.assertEqual(result_data[0]['product_name'], "Product1")
        self.assertEqual(result_data[0]['category_name'], "Category1")


if __name__ == '__main__':
    # unittest.main()
    spark = SparkSession.builder \
        .appName("ProductsCategoriesExample") \
        .master("local[2]") \
        .getOrCreate()

    # Создаем тестовые данные
    products_data = [
        (1, "MacBook Pro"),
        (2, "iPhone"),
        (3, "Coffee Mug"),
        (4, "Monitor")
    ]

    categories_data = [
        (1, "Electronics"),
        (2, "Computers"),
        (3, "Mobile Devices"),
        (4, "Accessories")
    ]

    links_data = [
        (1, 1),  # MacBook Pro - Electronics
        (1, 2),  # MacBook Pro - Computers
        (2, 1),  # iPhone - Electronics
        (2, 3),  # iPhone - Mobile Devices
        (4, 1),  # Monitor - Electronics
        (4, 4)  # Monitor - Accessories
    ]

    # Создаем датафреймы
    products_df = spark.createDataFrame(products_data, ["product_id", "product_name"])
    categories_df = spark.createDataFrame(categories_data, ["category_id", "category_name"])
    links_df = spark.createDataFrame(links_data, ["product_id", "category_id"])

    # Используем наш метод
    result_df = get_products_with_categories(products_df, categories_df, links_df)

    print("Результат:")
    result_df.show()

    # Ожидаемый вывод:
    # +------------+--------------+
    # | product_name | category_name |
    # +------------+--------------+
    # | Coffee Mug  | null         |  <- Продукт без категорий
    # | MacBook Pro | Computers    |
    # | MacBook Pro | Electronics  |
    # | iPhone     | Electronics  |
    # | iPhone     | Mobile Devices|
    # | Monitor    | Accessories  |
    # | Monitor    | Electronics  |
    # +------------+--------------+