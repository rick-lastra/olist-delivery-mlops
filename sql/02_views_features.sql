-- 1. Geolocalización agregada por código postal (evita explosión de filas en joins)
CREATE OR REPLACE VIEW features.v_geo_zip AS
SELECT
    geolocation_zip_code_prefix AS zip_prefix,
    AVG(geolocation_lat) AS lat,
    AVG(geolocation_lng) AS lng
FROM raw.geolocation
GROUP BY geolocation_zip_code_prefix;

-- 2. Agregados de ítems y producto por pedido
CREATE OR REPLACE VIEW features.v_order_items_agg AS
SELECT
    oi.order_id,
    COUNT(*) AS n_items,
    COUNT(DISTINCT oi.seller_id) AS n_sellers,
    MIN(oi.seller_id) AS primary_seller_id,
    SUM(oi.price) AS total_price,
    SUM(oi.freight_value) AS total_freight,
    SUM(COALESCE(p.product_weight_g, 0)) AS total_weight_g,
    SUM(
        COALESCE(p.product_length_cm, 0)
        * COALESCE(p.product_height_cm, 0)
        * COALESCE(p.product_width_cm, 0)
    ) AS total_volume_cm3
FROM raw.order_items oi
LEFT JOIN raw.products p
    ON oi.product_id = p.product_id
GROUP BY oi.order_id;

-- 3. Dataset principal para Modelo 1 (clasificación: is_late)
CREATE OR REPLACE VIEW features.v_delivery_dataset AS
WITH base_orders AS (
    SELECT
        o.order_id,
        o.customer_id,
        o.order_purchase_timestamp,
        o.order_estimated_delivery_date,
        CASE
            WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date
            THEN 1
            ELSE 0
        END AS is_late
    FROM raw.orders o
    WHERE o.order_status = 'delivered'
      AND o.order_delivered_customer_date IS NOT NULL
      AND o.order_estimated_delivery_date IS NOT NULL
      AND o.order_purchase_timestamp IS NOT NULL
),
joined AS (
    SELECT
        bo.order_id,
        bo.order_purchase_timestamp,
        bo.is_late,
        EXTRACT(EPOCH FROM (bo.order_estimated_delivery_date - bo.order_purchase_timestamp))
            / 86400.0 AS estimated_delivery_days,
        EXTRACT(DOW FROM bo.order_purchase_timestamp)::INTEGER AS purchase_dow,
        EXTRACT(MONTH FROM bo.order_purchase_timestamp)::INTEGER AS purchase_month,
        EXTRACT(HOUR FROM bo.order_purchase_timestamp)::INTEGER AS purchase_hour,
        ia.n_items,
        ia.n_sellers,
        ia.primary_seller_id,
        ia.total_price,
        ia.total_freight,
        ia.total_weight_g,
        ia.total_volume_cm3,
        c.customer_state,
        s.seller_state,
        CASE WHEN c.customer_state = s.seller_state THEN 1 ELSE 0 END AS same_state,
        cg.lat AS cust_lat,
        cg.lng AS cust_lng,
        sg.lat AS sell_lat,
        sg.lng AS sell_lng
    FROM base_orders bo
    INNER JOIN features.v_order_items_agg ia
        ON bo.order_id = ia.order_id
    LEFT JOIN raw.customers c
        ON bo.customer_id = c.customer_id
    LEFT JOIN raw.sellers s
        ON ia.primary_seller_id = s.seller_id
    LEFT JOIN features.v_geo_zip cg
        ON c.customer_zip_code_prefix = cg.zip_prefix
    LEFT JOIN features.v_geo_zip sg
        ON s.seller_zip_code_prefix = sg.zip_prefix
),
with_history AS (
    SELECT
        *,
        COUNT(*) OVER w_seller AS seller_prev_orders,
        AVG(is_late::DOUBLE PRECISION) OVER w_seller AS seller_prev_late_rate,
        CASE
            WHEN cust_lat IS NOT NULL AND cust_lng IS NOT NULL
             AND sell_lat IS NOT NULL AND sell_lng IS NOT NULL
            THEN 2 * 6371.0 * ASIN(
                SQRT(
                    LEAST(
                        1.0,
                        POWER(SIN(RADIANS(cust_lat - sell_lat) / 2), 2)
                        + COS(RADIANS(sell_lat)) * COS(RADIANS(cust_lat))
                        * POWER(SIN(RADIANS(cust_lng - sell_lng) / 2), 2)
                    )
                )
            )
            ELSE NULL
        END AS haversine_km
    FROM joined
    WINDOW w_seller AS (
        PARTITION BY primary_seller_id
        ORDER BY order_purchase_timestamp, order_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    )
)
SELECT
    order_id,
    order_purchase_timestamp,
    estimated_delivery_days,
    purchase_dow,
    purchase_month,
    purchase_hour,
    n_items,
    n_sellers,
    total_price,
    total_freight,
    total_weight_g,
    total_volume_cm3,
    same_state,
    haversine_km,
    seller_prev_orders,
    COALESCE(seller_prev_late_rate, 0.0) AS seller_prev_late_rate,
    is_late
FROM with_history;

-- 4. Serie de tiempo diaria para Modelo 2 (forecasting)
CREATE OR REPLACE VIEW features.v_daily_orders AS
SELECT
    order_purchase_timestamp::DATE AS order_date,
    COUNT(*) AS n_orders
FROM raw.orders
WHERE order_purchase_timestamp IS NOT NULL
GROUP BY order_purchase_timestamp::DATE
ORDER BY order_date;