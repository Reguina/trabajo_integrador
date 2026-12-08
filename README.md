Predicción de churn bancario

Trabajo práctico integrador de la materia Implementación de modelos de aprendizaje automático (2026).

En este proyecto desarrollamos un modelo que estima la probabilidad de que un cliente deje el banco. La idea es que el equipo de Retención de Banco Berlin (una organización ficticia) pueda usarlo cada mes para decidir a qué clientes contactar primero, antes de que se vayan.

La aplicación está publicada en https://trabajointegrador-implementacion-uba.streamlit.app/

Qué hay en el repositorio

El repositorio está organizado en varias carpetas. En la carpeta principal está el archivo app.py, que contiene la aplicación web hecha con Streamlit, y el archivo requirements.txt, con las librerías necesarias para ejecutarla.

La carpeta src guarda el código que comparten el notebook y la aplicación. El archivo features.py contiene las transformaciones del pipeline, es decir, la construcción de las variables que usa el modelo y su preparación. El archivo prediccion.py se encarga de cargar el modelo, validar los datos de los clientes, hacer las predicciones y registrarlas en la bitácora.

En la carpeta modelos está el modelo elegido, un Gradient Boosting, guardado en dos archivos: modelo_churn_v1.0.0.joblib, que contiene el pipeline completo junto con el modelo entrenado, y modelo_churn_v1.0.0.json, que registra la versión, los hiperparámetros, el umbral de contacto y las métricas obtenidas en la evaluación. También probamos una regresión logística y un Random Forest; el Gradient Boosting fue el de mejor desempeño.

La carpeta notebooks contiene el notebook Trabajo_practico_integrador.ipynb, donde se hace la limpieza de los datos, el análisis exploratorio, la construcción del pipeline, el entrenamiento y la selección del modelo, el monitoreo y la interpretación.

En la carpeta data están el archivo produccion.csv, que es el lote de clientes que reservamos para simular la puesta en producción, y el archivo ejemplo_clientes.csv, un archivo chico para probar la aplicación.

La carpeta bitacora es donde la aplicación guarda el registro de las predicciones. En Streamlit Community Cloud este archivo es temporal, por lo que la copia correspondiente al lote de producción está en la carpeta monitoreo.

En la carpeta monitoreo están las predicciones del lote de producción (predicciones.csv) y la bitácora descargada después de procesarlo (bitacora.csv), que se usan en el análisis de monitoreo del notebook.

Los datos

Trabajamos con el conjunto Bank Churn Prediction de Kaggle (https://www.kaggle.com/datasets/willianoliveiragibin/bank-churn-prediction), que tiene 175.028 registros y se publica con licencia CC0, es decir, de dominio público. Después de eliminar duplicados y valores no válidos quedan 174.457 clientes. El archivo original, bank-churn.csv, pesa 37 MB y no lo incluimos en el repositorio porque supera el límite de 25 MB que permite la página web de GitHub, pero se puede descargar desde ese enlace.

A partir de ese archivo, el notebook separa a los clientes en tres grupos. El primero, con 118.630 clientes (el 68 % del total), se usa para entrenar los modelos. El segundo, con 29.658 clientes (el 17 %), se usa para evaluarlos y elegir el mejor. El tercero, con 26.169 clientes (el 15 % restante), se reserva desde el principio para simular a los clientes nuevos que llegarían una vez publicado el modelo.

Cómo ejecutar el proyecto
El notebook

El notebook está pensado para ejecutarse en Google Colab. Para hacerlo, hay que entrar a Colab, subir el notebook desde el menú Archivo → Subir notebook y subir también el archivo bank-churn.csv a la carpeta principal de Colab (/content/), que es donde el notebook lo busca. Después alcanza con ir a Entorno de ejecución → Ejecutar todo. Al terminar, el notebook guarda el modelo en la carpeta modelos de Colab, y esos dos archivos son los que hay que subir a la carpeta modelos del repositorio.

Entrenamos el modelo con Python 3.13 y scikit-learn 1.6.1, que eran las versiones de Colab en ese momento. Es importante que requirements.txt indique la misma versión de scikit-learn, porque un modelo guardado con una versión puede no abrir con otra.

La aplicación en una computadora

Con Python 3.13 instalado, desde la carpeta del repositorio:

pip install -r requirements.txt
streamlit run app.py

La aplicación se abre en el navegador, en http://localhost:8501.

La aplicación publicada

La publicamos de forma gratuita en Streamlit Community Cloud. Para hacerlo, hay que entrar a share.streamlit.io con la cuenta de GitHub, elegir Create app, seleccionar este repositorio, la rama main y el archivo app.py, y en Advanced settings elegir Python 3.13. Después de hacer clic en Deploy, la aplicación queda en línea, y cada cambio que se sube al repositorio la actualiza automáticamente.

Cómo se usa la aplicación

La aplicación tiene tres pestañas. En la primera, Consultar un cliente, se cargan los diez datos de un cliente en un formulario y la aplicación muestra su probabilidad de dejar el banco y si conviene contactarlo.

En la segunda, Cargar un archivo, se sube un archivo CSV con muchos clientes y la aplicación devuelve las predicciones de todos, ordenadas de mayor a menor riesgo y listas para descargar. Si algún cliente tiene datos inválidos, por ejemplo una edad imposible o un país que el modelo no conoce, la aplicación lo deja afuera y avisa cuántos fueron. Para probar esta pestaña se puede usar el archivo data/ejemplo_clientes.csv.

El archivo que se sube tiene que incluir las columnas CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember y EstimatedSalary. En Geography se acepta France, Germany o Spain, y en Gender, Female o Male. Si el archivo tiene otras columnas, como un número de cliente, se conservan en el resultado.

En la tercera pestaña, Bitácora, se pueden ver todas las predicciones que se hicieron y descargarlas.

La aplicación recomienda contactar a un cliente cuando su probabilidad de irse es del 38 % o más. Elegimos ese umbral porque, con él, se contacta aproximadamente al 20 % de la cartera, que es la capacidad que suponemos que tiene el equipo de Retención. El valor está guardado en el archivo .json del modelo, así que si en el futuro se reentrena, el nuevo modelo trae su propio umbral.

La bitácora

Cada vez que la aplicación hace una predicción, ya sea de un cliente o de un archivo completo, agrega una fila por cliente al archivo bitacora/bitacora.csv. En cada fila queda registrado cuándo se hizo la predicción, qué versión del modelo la hizo y si vino del formulario o de un archivo, junto con un código que agrupa todas las predicciones de una misma consulta o archivo. También se guardan los diez datos del cliente tal como llegaron a la aplicación, la probabilidad que calculó el modelo, la recomendación de contactarlo o no y cuánto tiempo tardó la predicción.

Guardamos los datos completos de cada cliente, y no solo un resumen, porque los necesitamos en el monitoreo para comparar a los clientes nuevos con los del entrenamiento.

Hay un detalle a tener en cuenta: en Streamlit Community Cloud los archivos no se guardan de forma permanente, así que la bitácora se borra cada vez que la aplicación se reinicia. Por eso, después de procesar un archivo, conviene descargarla desde la pestaña Bitácora.

El monitoreo

Para simular la puesta en producción, procesamos en la aplicación publicada los 26.169 clientes del lote reservado y analizamos el resultado en el notebook. En el lote completo, el modelo rindió por debajo del intervalo de confianza que habíamos calculado en la evaluación (un AUC de 0,880, cuando el mínimo esperado era 0,886).

Al analizar a los clientes en el orden en que llegaron, encontramos que el lote tiene dos partes. En los primeros 16.650 clientes, el modelo funciona igual que en la evaluación. En los últimos 9.519, el perfil de los clientes cambia (hay menos clientes con saldo 0 y el salario promedio es más bajo) y el modelo rinde peor. Nuestra hipótesis es que esa segunda parte corresponde a los clientes reales del conjunto original a partir del cual se generaron los datos sintéticos, que el modelo nunca vio en el entrenamiento.

Para detectar estos cambios usamos la prueba de Kolmogorov-Smirnov y el índice PSI, y propusimos un criterio de reentrenamiento que combina controles sobre los datos, sobre la operación y sobre el desempeño del modelo. Según ese criterio, el modelo debería reentrenarse incorporando clientes con el perfil de esa segunda parte.

La interpretación

Para entender qué aprendió el modelo usamos la importancia por permutación, que mide cuánto empeora el modelo cuando se mezclan al azar los valores de una variable. Las variables que más pesan son la cantidad de productos y la edad, seguidas por la actividad del cliente, el saldo y el país. En cambio, el score crediticio, el salario, la antigüedad y la tarjeta de crédito casi no influyen. También explicamos tres predicciones individuales, midiendo cuánto cambia la probabilidad de cada cliente cuando se reemplaza cada uno de sus datos por el valor típico de la cartera.

Organización del trabajo

Organizamos el trabajo en cinco sprints con un backlog de tareas en GitHub Projects: https://github.com/users/Reguina/projects/9
