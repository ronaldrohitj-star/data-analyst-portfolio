use project_movie_database;

show tables;

select * from directors;

select * from directors limit 10;

describe directors;

select count(*) as Total_Directors from directors;

select * from movies;

select * from movies limit 10;

describe movies;

select count(*) as Total_movie from movies;

select 
 m.id, 
 m.title,
 m.director_id,
 d.name as director_name
from movies m 
left join directors d
 on m.director_id =d.id
; 

SELECT *
FROM directors
WHERE name IN ('James Cameron', 'Luc Besson', 'John Woo');

SELECT *
FROM directors
WHERE name like 'S%';

select count(*) as female_directors from directors where Gender = 1 ;

select * from directors where Gender = 1 order by id asc limit 1 offset 9 ;

select 
 title,
 popularity 
from movies 
order by popularity desc 
limit 3 ;

select 
 title,
 budget,
 revenue
from movies 
order by revenue desc 
limit 3;

SELECT release_date, title, vote_average, vote_count
FROM movies
LIMIT 10;
SELECT
    title,
    release_date,
    vote_average,
    vote_count
FROM movies
WHERE release_date >= '2000-01-01'
  AND vote_average IS NOT NULL
ORDER BY vote_average DESC, vote_count DESC
LIMIT 1;



SELECT
    d.id,
    d.name AS director_name,
    m.title as movie_name
FROM directors d
left join movies m
    ON d.id = m.director_id 
WHERE d.name = 'Brenda Chapman';

select id, name from directors where name  like'%Brenda%';

SELECT
    m.title,
    d.name AS director_name
FROM movies m
JOIN directors d
    ON m.director_id = d.id
WHERE d.id = 4801;

select * from movies where director_id = 4801;
SELECT DISTINCT director_id
FROM movies
ORDER BY director_id;

SELECT
    d.name AS director_name,
    COUNT(m.id) AS total_movies
FROM directors d
JOIN movies m
    ON d.id = m.director_id
GROUP BY d.id, d.name
ORDER BY total_movies DESC
LIMIT 1;

SELECT
    d.name AS director_name,
    SUM(m.revenue) AS total_revenue
FROM directors d
JOIN movies m
    ON d.id = m.director_id
GROUP BY d.id, d.name
ORDER BY total_revenue DESC
LIMIT 1;












































































