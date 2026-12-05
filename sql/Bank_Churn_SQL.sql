-- Bank Customer Churn: SQL analysis 
-- Exited is 1 (left) or 0 (stayed), so AVG(Exited) = churn rate


CREATE DATABASE IF NOT EXISTS bank_churn;
USE bank_churn;

DROP VIEW IF EXISTS v_features;
DROP TABLE IF EXISTS churn;

CREATE TABLE churn (
    RowNumber       INT,
    CustomerId      INT,
    Surname         VARCHAR(50),
    CreditScore     INT,
    Geography       VARCHAR(20),
    Gender          VARCHAR(10),
    Age             INT,
    Tenure          INT,
    Balance         DECIMAL(12, 2),
    NumOfProducts   INT,
    HasCrCard       INT,
    IsActiveMember  INT,
    EstimatedSalary DECIMAL(12, 2),
    Exited          INT
);

LOAD DATA INFILE 'C:/ProgramData/MySQL/MySQL Server 8.0/Uploads/Churn_Modelling.csv'
INTO TABLE churn
CHARACTER SET latin1
FIELDS TERMINATED BY ','
OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\r\n'
IGNORE 1 ROWS
(@RowNumber, @CustomerId, @Surname, @CreditScore, @Geography, @Gender, @Age, @Tenure,
 @Balance, @NumOfProducts, @HasCrCard, @IsActiveMember, @EstimatedSalary, @Exited)
SET
  RowNumber       = NULLIF(@RowNumber, ''),
  CustomerId      = NULLIF(@CustomerId, ''),
  Surname         = NULLIF(@Surname, ''),
  CreditScore     = NULLIF(@CreditScore, ''),
  Geography       = NULLIF(@Geography, ''),
  Gender          = NULLIF(@Gender, ''),
  Age             = NULLIF(@Age, ''),
  Tenure          = NULLIF(@Tenure, ''),
  Balance         = NULLIF(@Balance, ''),
  NumOfProducts   = NULLIF(@NumOfProducts, ''),
  HasCrCard       = NULLIF(@HasCrCard, ''),
  IsActiveMember  = NULLIF(@IsActiveMember, ''),
  EstimatedSalary = NULLIF(@EstimatedSalary, ''),
  Exited          = NULLIF(@Exited, '');

-- Features from notebook 02 (97198.54 is the median balance)
CREATE VIEW v_features AS
SELECT *,
       CASE WHEN Balance = 0 THEN 1 ELSE 0 END          AS Zero_Balance,
       Balance / (EstimatedSalary + 1)                  AS Balance_Salary_Ratio,
       CASE WHEN NumOfProducts >= 3 THEN 1 ELSE 0 END   AS Products_Bucket,
       CASE WHEN IsActiveMember = 0 THEN Age ELSE 0 END AS Age_Inactive,
       CASE WHEN Geography = 'Germany' AND Balance > 97198.54
            THEN 1 ELSE 0 END                           AS Germany_HighBal
FROM churn;


-- Q1. Are there duplicate rows?
-- Summary: no duplicates.
WITH my_cte AS (
    SELECT ROW_NUMBER() OVER (
               PARTITION BY CreditScore, Geography, Gender, Age, Tenure, Balance,
                            NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Exited
               ORDER BY CustomerId) AS d
    FROM churn
)
SELECT COUNT(*) AS duplicate_rows
FROM my_cte
WHERE d > 1;

-- Q2. Are there missing values?
-- Summary: no missing values.
SELECT
    SUM(CASE WHEN CreditScore     IS NULL THEN 1 ELSE 0 END) AS CreditScore,
    SUM(CASE WHEN Geography       IS NULL THEN 1 ELSE 0 END) AS Geography,
    SUM(CASE WHEN Gender          IS NULL THEN 1 ELSE 0 END) AS Gender,
    SUM(CASE WHEN Age             IS NULL THEN 1 ELSE 0 END) AS Age,
    SUM(CASE WHEN Tenure          IS NULL THEN 1 ELSE 0 END) AS Tenure,
    SUM(CASE WHEN Balance         IS NULL THEN 1 ELSE 0 END) AS Balance,
    SUM(CASE WHEN NumOfProducts   IS NULL THEN 1 ELSE 0 END) AS NumOfProducts,
    SUM(CASE WHEN HasCrCard       IS NULL THEN 1 ELSE 0 END) AS HasCrCard,
    SUM(CASE WHEN IsActiveMember  IS NULL THEN 1 ELSE 0 END) AS IsActiveMember,
    SUM(CASE WHEN EstimatedSalary IS NULL THEN 1 ELSE 0 END) AS EstimatedSalary,
    SUM(CASE WHEN Exited          IS NULL THEN 1 ELSE 0 END) AS Exited
FROM churn;




-- Q3. How big is the problem?
-- Summary: 2,037 of 10,000 customers left (20.4%), taking about $186M.
SELECT COUNT(*) AS customers,
       SUM(Exited) AS churned,
       ROUND(AVG(Exited) * 100, 1) AS churn_pct,
       SUM(CASE WHEN Exited = 1 THEN Balance ELSE 0 END) AS deposits_lost
FROM churn;

-- Q4. How are leavers different from stayers?
-- Summary: leavers are older and hold more money. Credit score, tenure and salary are close.
SELECT Exited,
       ROUND(AVG(CreditScore), 0)     AS avg_credit_score,
       ROUND(AVG(Age), 1)             AS avg_age,
       ROUND(AVG(Tenure), 1)          AS avg_tenure,
       ROUND(AVG(Balance), 0)         AS avg_balance,
       ROUND(AVG(EstimatedSalary), 0) AS avg_salary
FROM churn
GROUP BY Exited;

-- Q5. Which gender leaves more?
-- Summary: women 25.1%, men 16.5%.
SELECT Gender,
       COUNT(*) AS customers,
       SUM(Exited) AS churned,
       ROUND(AVG(Exited) * 100, 1) AS churn_pct
FROM churn
GROUP BY Gender;

-- Q6. Does activity or a credit card matter?
-- Summary: activity matters (26.9% vs 14.3%). A credit card does not (20.2% vs 20.8%).
SELECT
    ROUND(AVG(CASE WHEN IsActiveMember = 0 THEN Exited END) * 100, 1) AS inactive_churn,
    ROUND(AVG(CASE WHEN IsActiveMember = 1 THEN Exited END) * 100, 1) AS active_churn,
    ROUND(AVG(CASE WHEN HasCrCard = 1 THEN Exited END) * 100, 1)      AS card_churn,
    ROUND(AVG(CASE WHEN HasCrCard = 0 THEN Exited END) * 100, 1)      AS no_card_churn
FROM churn;

-- Q7. Which country has the highest churn?
-- Summary: Germany (32.4%) is about double Spain and France.
SELECT *, RANK() OVER (ORDER BY churn_pct DESC) AS r
FROM (
    SELECT Geography,
           COUNT(*) AS customers,
           ROUND(AVG(Exited) * 100, 1) AS churn_pct,
           ROUND(AVG(Balance), 0) AS avg_balance
    FROM churn
    GROUP BY Geography
) t;

-- Q8. Which product count loses the most money?
-- Summary: 1 product loses the most (about $130M). 2 products is the safest (7.6%).
SELECT *, RANK() OVER (ORDER BY deposits_lost DESC) AS r
FROM (
    SELECT NumOfProducts,
           COUNT(*) AS customers,
           ROUND(AVG(Exited) * 100, 1) AS churn_pct,
           SUM(CASE WHEN Exited = 1 THEN Balance ELSE 0 END) AS deposits_lost
    FROM churn
    GROUP BY NumOfProducts
) t;

-- Q9. Do customers over 41 leave more?
-- Summary: yes, 39.9% vs 11.1%.
SELECT CASE WHEN Age > 41 THEN 'Over 41' ELSE '41 or younger' END AS AgeGroup,
       COUNT(*) AS customers,
       ROUND(AVG(Exited) * 100, 1) AS churn_pct
FROM churn
GROUP BY AgeGroup;

-- Q10. Does having a balance matter in each age group?
-- Summary: customers with a balance leave more in both age groups. Highest: over 41 (44.9%).
SELECT CASE WHEN Age > 41 THEN 'Over 41' ELSE '41 or younger' END AS AgeGroup,
       CASE WHEN Balance = 0 THEN 'Zero balance' ELSE 'Has balance' END AS BalanceGroup,
       COUNT(*) AS customers,
       ROUND(AVG(Exited) * 100, 1) AS churn_pct
FROM churn
GROUP BY AgeGroup, BalanceGroup
ORDER BY churn_pct DESC;

-- Q11. Which group is the most at risk?
-- Summary: women over 41 with a balance (51.8%).
SELECT Gender,
       CASE WHEN Age > 41 THEN 'Over 41' ELSE '41 or younger' END AS AgeGroup,
       CASE WHEN Balance = 0 THEN 'Zero balance' ELSE 'Has balance' END AS BalanceGroup,
       COUNT(*) AS customers,
       ROUND(AVG(Exited) * 100, 1) AS churn_pct
FROM churn
GROUP BY Gender, AgeGroup, BalanceGroup
ORDER BY churn_pct DESC;

-- Q12. Does salary matter?
-- Summary: no, above and below average salary churn at almost the same rate.
SELECT CASE WHEN EstimatedSalary > (SELECT AVG(EstimatedSalary) FROM churn)
            THEN 'Above average' ELSE 'Below average' END AS SalaryGroup,
       COUNT(*) AS customers,
       ROUND(AVG(Exited) * 100, 1) AS churn_pct
FROM churn
GROUP BY SalaryGroup;

-- Q13. Do leavers hold more money at every tenure?
-- Summary: yes, in all years from 0 to 10.
SELECT Tenure,
       ROUND(AVG(CASE WHEN Exited = 0 THEN Balance END), 0) AS stayed_balance,
       ROUND(AVG(CASE WHEN Exited = 1 THEN Balance END), 0) AS left_balance
FROM churn
GROUP BY Tenure
ORDER BY Tenure;


-- ============================================================
-- Feature checks and retention actions
-- ============================================================

-- Q14. Churn rate by country and number of products
-- Summary: Germany is highest for 1, 2 and 3 products. All 4-product customers left.
SELECT Geography,
       ROUND(AVG(CASE WHEN NumOfProducts = 1 THEN Exited END) * 100, 1) AS products_1,
       ROUND(AVG(CASE WHEN NumOfProducts = 2 THEN Exited END) * 100, 1) AS products_2,
       ROUND(AVG(CASE WHEN NumOfProducts = 3 THEN Exited END) * 100, 1) AS products_3,
       ROUND(AVG(CASE WHEN NumOfProducts = 4 THEN Exited END) * 100, 1) AS products_4
FROM churn
GROUP BY Geography;

-- Q15. Do the new features find churners?
-- Summary: 3+ products together with Germany high balance is the riskiest (92.2%).
SELECT Products_Bucket,
       Germany_HighBal,
       COUNT(*) AS customers,
       ROUND(AVG(Exited) * 100, 1) AS churn_pct
FROM v_features
GROUP BY Products_Bucket, Germany_HighBal
ORDER BY churn_pct DESC;

-- Q16. Where did the most money leave?
-- Summary: Germany customers with 1 product (about $70M).
SELECT Geography,
       NumOfProducts,
       COUNT(*) AS churned,
       SUM(Balance) AS lost_balance
FROM churn
WHERE Exited = 1
GROUP BY Geography, NumOfProducts
ORDER BY lost_balance DESC;

-- Q17. Who should be offered a second product?
-- Summary: top 20 current one-product customers in high-churn countries (all Germany).
SELECT CustomerId, Surname, Geography, Age, Balance
FROM churn
WHERE Geography IN (SELECT Geography FROM churn
                    GROUP BY Geography
                    HAVING AVG(Exited) > 0.204)      -- bank churn rate
  AND NumOfProducts = 1
  AND Balance > (SELECT AVG(Balance) FROM churn)
  AND Exited = 0
ORDER BY Balance DESC
LIMIT 20;

-- Q18. What was the biggest balance lost in each country?
-- Summary: one customer per country, the largest is in Spain.
SELECT Geography, CustomerId, Surname, Balance
FROM churn
WHERE (Geography, Balance) IN (SELECT Geography, MAX(Balance) FROM churn
                               WHERE Exited = 1
                               GROUP BY Geography)
  AND Exited = 1
ORDER BY Balance DESC;

-- Q19. Which inactive customers should we call first?
-- Summary: the top 2 balances in each country.
WITH my_cte AS (
    SELECT CustomerId, Surname, Geography, Balance,
           DENSE_RANK() OVER (PARTITION BY Geography ORDER BY Balance DESC) AS rn
    FROM churn
    WHERE IsActiveMember = 0 AND Exited = 0
)
SELECT *
FROM my_cte
WHERE rn <= 2;

-- Q20. Priority list: over 41 with above-average balance for their country
-- Summary: current customers to protect, highest balance first.
SELECT c.CustomerId, c.Surname, c.Geography, c.Age, c.Balance
FROM churn c
INNER JOIN (
    SELECT Geography, AVG(Balance) AS avg_balance
    FROM churn
    GROUP BY Geography
) g ON c.Geography = g.Geography
WHERE c.Age > 41
  AND c.Exited = 0
  AND c.Balance > g.avg_balance
ORDER BY c.Balance DESC;
